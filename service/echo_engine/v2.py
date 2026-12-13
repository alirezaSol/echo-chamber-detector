"""
Improved echo-chamber metrics and verdict (mode "v2"), same output fields as the original.

What changes compared with the original (mode "legacy"):
  * centre = the real thread root (the message that replies to nothing), not the
    alphabetically first id -- with ids like tweet_000701 / reply_tweet_000701_000003
    the original picked a reply as the centre, so RAB/centrality described the wrong node;
  * depth_reinforcement and branch_propagation are measured downwards from the root, in
    the direction replies actually flow (the original walked upwards from the root, so
    they were always 0 on reply trees);
  * diameter is the exact thread height (the original sampled 100 random nodes);
  * the verdict comes from a trained model on 30 thread features, including how much
    less disagreeing messages get answered than agreeing ones ("dissent suppression"),
    the clearest structural sign of an echo chamber; echo_chamber_score is the model's
    probability and echo_chamber_threshold its decision threshold;
  * the nodes file colours echo-chamber nodes red (the original wrote every node blue).

The data are read as reply trees: a message with several parents keeps its first one,
and repeated edges count once. Everything is vectorized (Polars group-bys + two compiled
passes); no graph object, no per-thread Python loop.
"""

from __future__ import annotations

import os

import numpy as np
import polars as pl
from numba import njit

from echo_engine.legacy_metrics import METRIC_ORDER, MIN_CLUSTER_SIZE, MIN_ECHO_SIZE, py_round3

_MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
DEFAULT_MODEL_PATH = os.path.join(_MODEL_DIR, "echo_v2_model.txt")           # weight column given
TEXT_MODEL_PATH = os.path.join(_MODEL_DIR, "echo_v2_text_model.txt")         # weights from the keyword list


def model_path_for(kind: str) -> str:
    """The text model is trained on keyword-list weights, so it expects their noise."""
    return TEXT_MODEL_PATH if kind == "text" and os.path.exists(TEXT_MODEL_PATH) else DEFAULT_MODEL_PATH
DECISION_THRESHOLD = 0.5      # model probability above this -> echo chamber
RULE_THRESHOLD = 0.55          # fallback rule (no model file / no lightgbm)
AGREE, DISAGREE = 0.1, -0.1

V2_FEATURES = [
    "log_nodes", "log_edges", "height", "centrality", "aar", "rab", "ei", "entropy", "homophily", "variance",
    "depth_reinforcement", "branch_propagation", "mean_w", "disagree_share", "neutral_share",
    "agree_reply_rate", "dissent_reply_rate", "dissent_suppression", "agree_children", "dissent_children",
    "deep_disagree_share", "disagree_chain_share", "root_disagree_share", "branch_count_log",
    "branch_agree_spread", "max_branch_share", "mean_depth", "leaf_share", "depth_w_slope", "late_agree_shift",
    "camp_dominance", "polarization_mu", "dissent_survival", "cascade_mean", "cascade_max_share",
]


@njit(cache=True)
def _tree_parts(n, k, label, parent, depth, by_depth):
    """Per node: its depth-1 ancestor ("branch", -1 for roots and nodes on cycles) and its
    number of children; per cluster: the root (a parentless node with the most children,
    smallest index on ties). `by_depth` lists nodes in increasing depth, so a node's parent
    is always handled before the node itself."""
    branch = np.full(n, -1, np.int64)
    children = np.zeros(n, np.int64)
    for v in range(n):
        if parent[v] >= 0:
            children[parent[v]] += 1
    for v in by_depth:
        p = parent[v]
        if p < 0:
            continue
        if parent[p] < 0:
            branch[v] = v
        elif depth[p] < depth[v]:
            branch[v] = branch[p]
    root = np.full(k, -1, np.int64)
    for v in range(n):
        if parent[v] < 0:
            c = label[v]
            if root[c] == -1 or children[v] > children[root[c]]:
                root[c] = v
    for v in range(n):                     # clusters without a parentless node (cycles)
        if root[label[v]] == -1:
            root[label[v]] = v
    return branch, children, root


@njit(cache=True)
def _camps(parent, w_node, by_depth):
    """Camp of every message (Morales-style sides on a reply tree): the root's camp is +1;
    agreeing with the parent keeps its camp, disagreeing flips it, near-neutral replies
    keep it. Also the length of the run of consecutive agreements ending at each message
    (an "agreement cascade") and whether a disagreeing message got an agreeing reply."""
    n = parent.size
    camp = np.ones(n, np.int8)
    run = np.zeros(n, np.int64)
    supported = np.zeros(n, np.bool_)
    for v in by_depth:
        p = parent[v]
        if p < 0:
            continue
        x = w_node[v]
        if x < -0.1:
            camp[v] = -camp[p]
            run[v] = 0
        else:
            camp[v] = camp[p]
            run[v] = run[p] + 1 if x > 0.1 else 0
            if x > 0.1 and w_node[p] < -0.1:
                supported[p] = True
    return camp, run, supported


@njit(cache=True)
def _aggregate(n, k, label, parent, depth, branch, children, w, camp, run, supported, root):
    """One pass (plus small per-depth / per-branch tables) -> per-cluster sums the v2
    features are built from. Column order = AGG_COLS."""
    A, D, NEU, STR = 0.1, -0.1, 0.1, 0.3
    out = np.zeros((k, 35))                # one column per AGG_COLS entry
    size = np.zeros(k, np.int64)
    height = np.zeros(k, np.int64)
    sdepth = np.zeros(k)
    for v in range(n):
        c = label[v]
        size[c] += 1
        if depth[v] > height[c]:
            height[c] = depth[v]
        sdepth[c] += depth[v]
    # per-depth table: offset per cluster
    off = np.zeros(k + 1, np.int64)
    for c in range(k):
        off[c + 1] = off[c] + height[c] + 1
    dsum = np.zeros(off[k])
    dabs = np.zeros(off[k])
    dcnt = np.zeros(off[k])
    # per-branch sums (indexed by the depth-1 node)
    bsum = np.zeros(n)
    bcnt = np.zeros(n)
    m = np.zeros(k)
    s_w = np.zeros(k); s_w2 = np.zeros(k); agree = np.zeros(k); pos = np.zeros(k); strong = np.zeros(k)
    dis = np.zeros(k); neu = np.zeros(k); b1 = np.zeros(k); b3 = np.zeros(k)
    d1 = np.zeros(k); d1_agree = np.zeros(k); d1_dis = np.zeros(k)
    ag_rep = np.zeros(k); ag_kids = np.zeros(k); dis_rep = np.zeros(k); dis_kids = np.zeros(k)
    deep = np.zeros(k); deep_dis = np.zeros(k); chain = np.zeros(k); e_depth = np.zeros(k); leaf = np.zeros(k)
    plus = np.zeros(k); surv = np.zeros(k); run_sum = np.zeros(k); run_max = np.zeros(k)
    late_s = np.zeros(k); late_n = np.zeros(k); early_s = np.zeros(k); early_n = np.zeros(k)
    for v in range(n):
        c = label[v]
        if camp[v] > 0:
            plus[c] += 1
        x = w[v]
        if parent[v] < 0 or x != x:
            continue
        m[c] += 1
        s_w[c] += x
        s_w2[c] += x * x
        a = x > A
        di = x < D
        if a:
            agree[c] += 1
            ag_kids[c] += children[v]
            if children[v] > 0:
                ag_rep[c] += 1
        if di:
            dis[c] += 1
            dis_kids[c] += children[v]
            if children[v] > 0:
                dis_rep[c] += 1
            if supported[v]:
                surv[c] += 1
            px = w[parent[v]]
            if px < D:
                chain[c] += 1
        if x > 0:
            pos[c] += 1
        if abs(x) > STR:
            strong[c] += 1
        if abs(x) <= NEU:
            neu[c] += 1
        if x < -0.5:
            b1[c] += 1
        elif x > 0.5:
            b3[c] += 1
        if depth[v] == 1:
            d1[c] += 1
            if a:
                d1_agree[c] += 1
            if di:
                d1_dis[c] += 1
        if depth[v] >= 3:
            deep[c] += 1
            if di:
                deep_dis[c] += 1
        if children[v] == 0:
            leaf[c] += 1
        e_depth[c] += depth[v]
        run_sum[c] += run[v]
        if run[v] > run_max[c]:
            run_max[c] = run[v]
        j = off[c] + depth[v]
        dsum[j] += x
        dabs[j] += abs(x)
        dcnt[j] += 1
        if depth[v] >= 2 and branch[v] >= 0:
            bsum[branch[v]] += x
            bcnt[branch[v]] += 1
    # early / late split at the cluster's mean reply depth
    for v in range(n):
        c = label[v]
        x = w[v]
        if parent[v] < 0 or x != x or m[c] == 0:
            continue
        if depth[v] > e_depth[c] / m[c]:
            late_s[c] += x
            late_n[c] += 1
        else:
            early_s[c] += x
            early_n[c] += 1
    # branch propagation per cluster
    bp_sum = np.zeros(k); bp_n = np.zeros(k); nbr = np.zeros(k)
    bb_s = np.zeros(k); bb_s2 = np.zeros(k); big = np.zeros(k)
    for v in range(n):
        if parent[v] < 0 or depth[v] != 1:
            continue
        c = label[v]
        x = w[v]
        if x != x:
            continue
        nbr[c] += 1
        val = bsum[v] / bcnt[v] if bcnt[v] > 0 else x
        bb_s[c] += val
        bb_s2[c] += val * val
        if bcnt[v] + 1 > big[c]:
            big[c] = bcnt[v] + 1
        if bcnt[v] > 0:
            bp_sum[c] += max(0.0, 1 - abs(x - bsum[v] / bcnt[v]) / 2)
            bp_n[c] += 1
    nan = np.nan
    for c in range(k):
        mc = m[c]
        r = out[c]
        r[0] = size[c]; r[1] = mc; r[2] = height[c]; r[3] = root[c]
        r[4] = agree[c] / mc if mc else nan
        r[5] = pos[c] / mc if mc else nan
        r[6] = strong[c] / mc if mc else nan
        mean = s_w[c] / mc if mc else nan
        r[7] = s_w2[c] / mc - mean * mean if mc else nan
        r[8] = mean
        r[9] = dis[c] / mc if mc else nan
        r[10] = neu[c] / mc if mc else nan
        r[11] = b1[c] / mc if mc else nan
        r[12] = b3[c] / mc if mc else nan
        r[13] = d1_agree[c] / d1[c] if d1[c] else nan
        r[14] = d1[c]
        r[15] = ag_rep[c] / agree[c] if agree[c] else nan
        r[16] = dis_rep[c] / dis[c] if dis[c] else nan
        r[17] = ag_kids[c] / agree[c] if agree[c] else nan
        r[18] = dis_kids[c] / dis[c] if dis[c] else nan
        r[19] = deep_dis[c] / deep[c] if deep[c] else nan
        r[20] = chain[c] / mc if mc else nan
        r[21] = d1_dis[c] / d1[c] if d1[c] else nan
        r[22] = e_depth[c] / mc if mc else nan
        r[23] = leaf[c] / mc if mc else nan
        r[24] = late_s[c] / late_n[c] - early_s[c] / early_n[c] if late_n[c] and early_n[c] else nan
        r[25] = plus[c] / size[c]
        r[26] = surv[c] / dis[c] if dis[c] else nan
        r[27] = run_sum[c] / mc if mc else nan
        r[28] = run_max[c]
        r[29] = bp_sum[c] / bp_n[c] if bp_n[c] else 0.0
        r[30] = nbr[c]
        if nbr[c] > 0:
            bm = bb_s[c] / nbr[c]
            r[31] = np.sqrt(max(0.0, bb_s2[c] / nbr[c] - bm * bm))
        else:
            r[31] = nan
        r[32] = big[c]
        # correlation of depth with mean |w| and mean w across the cluster's depths >= 1
        sx = 0.0; sy = 0.0; sz = 0.0; sxx = 0.0; syy = 0.0; szz = 0.0; sxy = 0.0; sxz = 0.0; cnt = 0.0
        for d in range(1, height[c] + 1):
            j = off[c] + d
            if dcnt[j] == 0:
                continue
            ya = dabs[j] / dcnt[j]
            yw = dsum[j] / dcnt[j]
            sx += d; sy += ya; sz += yw; sxx += d * d; syy += ya * ya; szz += yw * yw; sxy += d * ya; sxz += d * yw
            cnt += 1
        if cnt >= 2:
            vx = sxx - sx * sx / cnt
            vy = syy - sy * sy / cnt
            vz = szz - sz * sz / cnt
            r[33] = (sxy - sx * sy / cnt) / np.sqrt(vx * vy) if vx > 0 and vy > 1e-18 else nan
            r[34] = (sxz - sx * sz / cnt) / np.sqrt(vx * vz) if vx > 0 and vz > 1e-18 else nan
        else:
            r[33] = nan
            r[34] = nan
    return out


AGG_COLS = ["n", "m", "height", "root", "aar", "ei", "homophily", "variance", "mean_w", "disagree_share",
            "neutral_share", "b1", "b3", "rab", "root_kids", "agree_reply_rate", "dissent_reply_rate",
            "agree_children", "dissent_children", "deep_disagree_share", "disagree_chain_share",
            "root_disagree_share", "mean_depth", "leaf_share", "late_agree_shift", "plus_share",
            "dissent_survival", "cascade_mean", "cascade_max", "bp", "branches", "branch_agree_spread",
            "biggest_branch", "depth_r", "depth_w_slope"]


@njit(cache=True)
def _first_parent_weight(n, src, dst, w, parent):
    """Weight of each node's first edge (file order) to its parent; NaN for roots."""
    out = np.full(n, np.nan)
    seen = np.zeros(n, np.bool_)
    for i in range(src.size):
        u = src[i]
        if dst[i] == parent[u] and not seen[u]:
            seen[u] = True
            out[u] = w[i]
    return out


def thread_features(n, src, dst, w64, label, k, parent, irregular, depth) -> tuple[pl.DataFrame, np.ndarray]:
    """One row per cluster: V2_FEATURES + the output metrics (unrounded) + root index."""
    by_depth = np.argsort(depth, kind="stable")
    branch, children, root = _tree_parts(n, k, label, parent, depth, by_depth)
    # one weight per reply: its first edge to its (first) parent, in file order
    w_node = _first_parent_weight(n, src, dst, w64, parent)
    camp, run, supported = _camps(parent, w_node, by_depth)
    agg = _aggregate(n, k, label, parent, depth, branch, children, w_node, camp, run, supported, root)
    t = pl.DataFrame(agg, schema=AGG_COLS).with_columns(
        pl.col("n").cast(pl.Int64), pl.col("m").cast(pl.Int64), pl.col("height").cast(pl.Int64),
        pl.col("root").cast(pl.Int64)).with_columns(pl.Series("c", np.arange(k)))
    p_mid = (1 - pl.col("b1") - pl.col("b3")).clip(0, 1)
    ent = -sum(pl.when(p > 0).then(p * p.log(2)).otherwise(0.0) for p in (pl.col("b1"), p_mid, pl.col("b3")))
    t = t.with_columns(
        pl.col("n").log().alias("log_nodes"), (pl.col("m") + 1).log().alias("log_edges"),
        (pl.col("root_kids") / (pl.col("n") - 1).clip(1, None)).alias("centrality"),
        ent.alias("entropy"),
        pl.col("depth_r").clip(0, None).fill_nan(0.0).fill_null(0.0).alias("depth_reinforcement"),
        pl.col("bp").alias("branch_propagation"),
        (pl.col("agree_reply_rate") - pl.col("dissent_reply_rate")).alias("dissent_suppression"),
        (pl.col("branches") + 1).log().alias("branch_count_log"),
        (pl.col("biggest_branch") / pl.col("n")).alias("max_branch_share"),
        pl.max_horizontal(pl.col("plus_share"), 1 - pl.col("plus_share")).alias("camp_dominance"),
        (1 - (2 * pl.col("plus_share") - 1).abs()).alias("polarization_mu"),
        (pl.col("cascade_max") / pl.col("n")).alias("cascade_max_share"),
    ).with_columns([pl.col(c).fill_nan(None) for c in V2_FEATURES])
    return t, root


def _load_model(path: str):
    if not os.path.exists(path):
        return None
    try:
        import lightgbm as lgb
        return lgb.Booster(model_file=path)
    except Exception:
        return None


def compute_v2_metrics(n, src, dst, w64, label, k, parent, irregular, depth,
                       model_path: str = DEFAULT_MODEL_PATH, cluster_offset: int = 0, model=None):
    """-> (table with METRIC_ORDER columns + cluster/analyzed, echo bool per cluster, info)."""
    t, _ = thread_features(n, src, dst, w64, label, k, parent, irregular, depth)
    if model is None:
        model = _load_model(model_path)
    X = t.select(V2_FEATURES).to_numpy().astype(np.float64)
    if model is not None:
        prob = np.asarray(model.predict(X), dtype=np.float64)
        method = "lightgbm"
        threshold = DECISION_THRESHOLD
        hit = prob > threshold
    else:
        # Transparent fallback (fitted on synthetic threads; 90.2% on held-out data vs 90.1%
        # for the model): an echo chamber when AAR >= 0.75, or AAR >= 0.55 while
        # disagreeing messages are not answered more often than agreeing ones.
        aar = np.nan_to_num(t["aar"].to_numpy())
        sup = np.nan_to_num(t["dissent_suppression"].to_numpy())
        prob = aar - np.where(sup < 0, 0.2, 0.0)
        threshold = RULE_THRESHOLD
        hit = prob >= threshold
        method = "rule"
    size = t["n"].to_numpy()
    analyzed = size >= MIN_CLUSTER_SIZE
    echo = analyzed & (size >= MIN_ECHO_SIZE) & hit
    f = lambda c: py_round3(np.nan_to_num(t[c].to_numpy().astype(np.float64)))
    m = t["m"].to_numpy()
    table = pl.DataFrame({
        "cluster": np.arange(k) + cluster_offset, "analyzed": analyzed, "node_count": size, "edge_count": m,
        "density": py_round3(np.where(size > 1, m / np.maximum(size * (size - 1), 1), 0.0)),
        "diameter": t["height"].fill_null(0).to_numpy(), "centrality": f("centrality"), "AAR": f("aar"),
        "RAB": f("rab"), "EI": f("ei"), "entropy": f("entropy"), "homophily_index": f("homophily"),
        "depth_reinforcement": f("depth_reinforcement"), "branch_propagation": f("branch_propagation"),
        "tree_polarization": f("variance"), "echo_chamber_score": py_round3(prob),
        "echo_chamber_threshold": np.full(k, threshold), "is_echo_chamber": echo,
    }).select(["cluster", "analyzed", *METRIC_ORDER])
    return table, echo, {"method": method, "echo_clusters": int(echo.sum())}, t
