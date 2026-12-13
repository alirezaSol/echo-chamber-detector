"""
The original 16 cluster metrics and echo-chamber rule, computed for all clusters at once.

Same definitions, same numbers, same rounding as the original SocialNetworkProcessor
(verified byte-for-byte on generated data, see tools/verify_legacy.py), but as grouped
array operations instead of a Python loop with a sub-graph per cluster.

Exactness notes (why a few clusters take a slow path):
  * the original keeps weights as float32; comparisons (w > 0.1 ...) are done on float32
    here too, so 0.1 counts the same way;
  * its variance is numpy's float32 np.var; we compute it in float64 and recompute the
    exact float32 value only for clusters whose rounded value or echo verdict could
    depend on the last bits;
  * Python's round(x, 3) is reproduced exactly (numpy rounding, then Python's own round
    for the rare values sitting on a .0005 boundary);
  * the cluster "center" is the alphabetically first node (as in the original) -- when it
    is not the thread root, depth_reinforcement and branch_propagation follow its
    ancestor chain with the original code;
  * clusters that are not reply trees (a node replying to two messages, cycles, or NaN
    weights) are computed entirely with the original per-cluster code.
  * diameter: the original samples 100 random nodes for clusters larger than 100 nodes,
    so its value can change from run to run; we return the exact value (the true tree
    height), which equals the original for clusters of up to 100 nodes and is never
    smaller than what the original reports above that.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from numba import njit

from echo_engine import legacy_reference as ref

MIN_CLUSTER_SIZE = 3            # smaller clusters are listed as "skipped"
MIN_ECHO_SIZE = 5               # smaller clusters are never echo chambers
DIAMETER_SAMPLE = 100
DIAMETER_EXACT_LIMIT = 2000     # irregular clusters up to this size get the exact diameter
_SEED = 20240101

METRIC_ORDER = ["node_count", "edge_count", "density", "diameter", "centrality", "AAR", "RAB", "EI",
                "entropy", "homophily_index", "depth_reinforcement", "branch_propagation",
                "tree_polarization", "echo_chamber_score", "echo_chamber_threshold", "is_echo_chamber"]


def py_round3(x: np.ndarray) -> np.ndarray:
    """Exactly Python's round(v, 3) for every element."""
    out = np.round(x, 3)
    scaled = x * 1000.0
    edge = np.abs(scaled - np.floor(scaled) - 0.5) < 1e-6
    for i in np.flatnonzero(edge & np.isfinite(x)):
        out[i] = round(float(x[i]), 3)
    return out


@njit(cache=True)
def _per_cluster(n, k, label, depth, irregular):
    """Cluster center (smallest node index), size, max depth, any irregular node."""
    center = np.full(k, -1, np.int64)
    size = np.zeros(k, np.int64)
    height = np.zeros(k, np.int64)
    bad = np.zeros(k, np.bool_)
    for i in range(n):
        c = label[i]
        if center[c] == -1:
            center[c] = i
        size[c] += 1
        if depth[i] > height[c]:
            height[c] = depth[i]
        if irregular[i]:
            bad[c] = True
    return center, size, height, bad


@njit(cache=True)
def _out_edge(n, src, w):
    """First out-edge weight of every node (file order) and how many out-edges it has."""
    w_out = np.zeros(n, np.float32)
    mult = np.zeros(n, np.int64)
    for i in range(src.size):
        u = src[i]
        if mult[u] == 0:
            w_out[u] = w[i]
        mult[u] += 1
    return w_out, mult


@njit(cache=True)
def _chain_vectorized(clusters, center, parent, w_out, mult):
    """depth_reinforcement and branch_propagation for reply-tree clusters whose center
    has a parent, following the center's ancestor chain (float64 approximation of the
    original; `need_exact` marks chains with repeated edges or values that sit on a
    rounding boundary, which then run the original code)."""
    k = clusters.size
    dr = np.zeros(k)
    bp = np.zeros(k)
    need_exact = np.zeros(k, np.bool_)
    for j in range(k):
        c = center[clusters[j]]
        chain = []
        u = c
        while parent[u] != -1:
            chain.append(u)
            u = parent[u]
        L = len(chain)                       # edges on the chain: chain[i] -> parent
        dup = False
        for i in range(L):
            if mult[chain[i]] != 1:
                dup = True
        if dup:
            need_exact[j] = True
            continue
        # depth_reinforcement: edges at depth 1..L-1, one per depth (no repeats here)
        if L - 1 >= 2:
            m0 = abs(np.float64(w_out[chain[1]]))
            close = True
            for i in range(1, L):
                mi = abs(np.float64(w_out[chain[i]]))
                if not (abs(mi - m0) <= 1e-8 + 1e-5 * abs(m0)):
                    close = False
            if close:
                dr[j] = 0.5
            else:
                mx = 0.0
                my = 0.0
                for i in range(1, L):
                    mx += i
                    my += abs(np.float64(w_out[chain[i]]))
                mx /= L - 1
                my /= L - 1
                sxy = 0.0
                sxx = 0.0
                syy = 0.0
                for i in range(1, L):
                    dx = i - mx
                    dy = abs(np.float64(w_out[chain[i]])) - my
                    sxy += dx * dy
                    sxx += dx * dx
                    syy += dy * dy
                corr = sxy / np.sqrt(sxx * syy)
                dr[j] = max(0.0, corr)
                sc = corr * 1000.0
                if abs(sc - np.floor(sc) - 0.5) < 1e-6 or abs(corr) < 1e-9:
                    need_exact[j] = True
        # branch_propagation: root->child weight vs the mean weight further up the chain
        if L >= 2:
            s = 0.0
            for i in range(1, L):
                s += np.float64(w_out[chain[i]])
            avg = s / (L - 1)
            v = max(0.0, 1.0 - abs(np.float64(w_out[c]) - avg) / 2.0)
            bp[j] = v
            sc = v * 1000.0
            if L - 1 > 1 and abs(sc - np.floor(sc) - 0.5) < 1e-4:
                need_exact[j] = True
    return dr, bp, need_exact


def _first_weights(src: np.ndarray, dst: np.ndarray, w: np.ndarray, n: int) -> np.ndarray:
    """A repeated (source, destination) pair keeps the weight of its first occurrence
    (what NetworKit's weight(u, v) returns to the original)."""
    key = pl.Series(src.astype(np.int64) * np.int64(n) + dst)
    if not key.is_duplicated().any():
        return w
    df = pl.DataFrame({"key": key, "w": w})
    return df.join(df.group_by("key", maintain_order=True).agg(pl.col("w").first().alias("wf")),
                   on="key", how="left", maintain_order="left")["wf"].to_numpy()


class LegacyResult:
    def __init__(self, table: pl.DataFrame, echo: np.ndarray, stats: dict):
        self.table = table      # one row per cluster, METRIC_ORDER columns + cluster/analyzed
        self.echo = echo        # bool per cluster (the metrics' verdict)
        self.stats = stats


@njit(cache=True)
def _edge_stats(k, label, src, dst, w, center):
    """One pass over the edges -> per-cluster counts the original metrics are built from.
    Comparisons are done in float32 like numpy does on the original's float32 weights
    (so a weight of exactly 0.1 is NOT > 0.1)."""
    t01, t03, t05, z = np.float32(0.1), np.float32(0.3), np.float32(0.5), np.float32(0.0)
    m = np.zeros(k, np.int64)
    agree = np.zeros(k, np.int64)
    pos = np.zeros(k, np.int64)
    strong = np.zeros(k, np.int64)
    b1 = np.zeros(k, np.int64)
    b2 = np.zeros(k, np.int64)
    b3 = np.zeros(k, np.int64)
    cin = np.zeros(k, np.int64)
    cin_agree = np.zeros(k, np.int64)
    sumw = np.zeros(k)
    nan = np.zeros(k, np.bool_)
    for i in range(src.size):
        c = label[src[i]]
        x = w[i]
        m[c] += 1
        if x != x:
            nan[c] = True
        if x > t01:
            agree[c] += 1
        if x > z:
            pos[c] += 1
        if abs(x) > t03:
            strong[c] += 1
        if x < -t05:
            b1[c] += 1
        elif x > t05:
            b3[c] += 1
        elif x >= -t05 and x <= t05:
            b2[c] += 1
        if dst[i] == center[c]:
            cin[c] += 1
            if x > t01:
                cin_agree[c] += 1
        sumw[c] += np.float64(x)
    mean = sumw / np.maximum(m, 1)
    ss = np.zeros(k)
    for i in range(src.size):
        c = label[src[i]]
        d = np.float64(w[i]) - mean[c]
        ss[c] += d * d
    return m, agree, pos, strong, b1, b2, b3, cin, cin_agree, ss / np.maximum(m, 1), nan


@njit(cache=True)
def _gather(label, src, flag):
    """Indices of the edges whose cluster is flagged (file order)."""
    cnt = 0
    for i in range(src.size):
        if flag[label[src[i]]]:
            cnt += 1
    out = np.empty(cnt, np.int64)
    j = 0
    for i in range(src.size):
        if flag[label[src[i]]]:
            out[j] = i
            j += 1
    return out


class _Edges:
    """cluster -> its edge indices in the original sub-graph order (by source node, then
    file order), built only for the few clusters that need the original code."""
    def __init__(self, label, src, clusters, k):
        flag = np.zeros(k, np.bool_)
        flag[clusters] = True
        idx = _gather(label, src, flag)
        cl = label[src[idx]]
        o = np.lexsort((idx, src[idx], cl))
        self.idx, cl = idx[o], cl[o]
        uniq, first = np.unique(cl, return_index=True)
        last = np.r_[first[1:], cl.size]
        self.span = {int(c): (a, b) for c, a, b in zip(uniq, first, last)}

    def __getitem__(self, c):
        a, b = self.span.get(int(c), (0, 0))
        return self.idx[a:b]


def compute_legacy_metrics(n: int, src: np.ndarray, dst: np.ndarray, w64: np.ndarray,
                           label: np.ndarray, k: int, parent: np.ndarray, irregular: np.ndarray,
                           depth: np.ndarray, cluster_offset: int = 0) -> LegacyResult:
    """cluster_offset: when this call covers a batch of clusters (chunked mode), the global
    id of its first cluster -- used for the output ids and the original's sampling seed."""
    w = _first_weights(src, dst, w64, n).astype(np.float32)
    center, size, height, bad = _per_cluster(n, k, label, depth, irregular)
    m, agree, pos, strong, b1, b2, b3, cin, cin_agree, var, nan = _edge_stats(k, label, src, dst, w, center)
    bad |= nan
    mf = m.astype(np.float64)
    msafe = np.maximum(mf, 1.0)
    aar, ei, homo = agree / msafe, pos / msafe, strong / msafe
    tot = (b1 + b2 + b3).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = 0.0
        for b in (b1, b2, b3):
            p = b / np.where(tot > 0, tot, 1.0)
            ent = ent + np.where(b > 0, p * np.log2(np.where(b > 0, p, 1.0)), 0.0)
        ent = -ent
    rab = np.where(cin > 0, cin_agree / np.maximum(cin, 1), 0.0)
    centrality = cin / np.maximum(size - 1, 1)
    density = np.where(size > 1, mf / np.maximum(size * (size - 1), 1), 0.0)
    dr = np.zeros(k)
    bp = np.zeros(k)
    diameter = height.astype(np.int64)
    analyzed = size >= MIN_CLUSTER_SIZE

    # --- center with a parent: its ancestor chain (compiled), exact code where needed ----
    chain_clusters = np.flatnonzero(analyzed & ~bad & (parent[center] != -1))
    w_out, mult = _out_edge(n, src, w)
    dr_c, bp_c, need_exact = _chain_vectorized(chain_clusters, center, parent, w_out, mult)
    dr[chain_clusters], bp[chain_clusters] = dr_c, bp_c
    full = np.flatnonzero(analyzed & bad)

    def final():
        r = {name: py_round3(v) for name, v in (("AAR", aar), ("RAB", rab), ("EI", ei), ("entropy", ent),
                                                ("homophily_index", homo), ("depth_reinforcement", dr),
                                                ("branch_propagation", bp), ("tree_polarization", var),
                                                ("centrality", centrality), ("density", density))}
        score_r = (0.25 * r["AAR"] + 0.25 * r["RAB"] + 0.20 * r["EI"] + 0.15 * (1 - r["entropy"])
                   + 0.10 * r["homophily_index"] + 0.03 * r["depth_reinforcement"]
                   + 0.01 * r["branch_propagation"] + 0.01 * r["tree_polarization"])
        score = (0.25 * aar + 0.25 * rab + 0.20 * ei + 0.15 * (1 - ent) + 0.10 * homo
                 + 0.03 * dr + 0.01 * bp + 0.01 * var)
        return r, py_round3(score_r), score

    threshold = 0.45 + np.minimum(0.05, size / 200)
    r, score_r, score = final()
    # float32 variance / chain values: original code where the last bits could matter
    scaled = var * 1000.0
    risky = np.flatnonzero(analyzed & ~bad & (
        (np.abs(scaled - np.floor(scaled) - 0.5) < 1e-3)
        | ((np.abs(score - threshold) < 1e-6) & (size >= MIN_ECHO_SIZE))))
    redo_chain = np.union1d(chain_clusters[need_exact], np.intersect1d(chain_clusters, risky))
    slow = np.union1d(np.union1d(full, risky), redo_chain).astype(np.int64)
    if slow.size:
        edges = _Edges(label, src, slow, k)
        for c in full:
            (aar[c], rab[c], ei[c], ent[c], homo[c], var[c], dr[c], bp[c], centrality[c],
             diameter[c]) = _full_cluster(c, label, edges[c], src, dst, w, int(center[c]),
                             cluster_offset)
        for c in redo_chain:
            dr[c], bp[c] = _chain_metrics(int(center[c]), parent, edges[c], src, dst, w)
        for c in risky:
            var[c] = float(np.var(w[edges[c]]))
        r, score_r, score = final()
    echo = (size >= MIN_ECHO_SIZE) & (score > threshold) & analyzed

    table = pl.DataFrame({
        "cluster": np.arange(k) + cluster_offset, "analyzed": analyzed,
        "node_count": size, "edge_count": m, "density": r["density"],
        "diameter": diameter, "centrality": r["centrality"], "AAR": r["AAR"], "RAB": r["RAB"],
        "EI": r["EI"], "entropy": r["entropy"], "homophily_index": r["homophily_index"],
        "depth_reinforcement": r["depth_reinforcement"], "branch_propagation": r["branch_propagation"],
        "tree_polarization": r["tree_polarization"], "echo_chamber_score": score_r,
        "echo_chamber_threshold": py_round3(threshold), "is_echo_chamber": echo,
    })
    stats = {"clusters": int(k), "analyzed": int(analyzed.sum()), "irregular_clusters": int(full.size),
             "chain_clusters": int(chain_clusters.size), "chain_exact_recomputed": int(redo_chain.size),
             "exact_variance_recomputed": int(risky.size)}
    return LegacyResult(table, echo, stats)


def _chain_metrics(center: int, parent, eidx, src, dst, w) -> tuple[float, float]:
    """depth_reinforcement and branch_propagation when the cluster center has a parent:
    they only involve the center's ancestor chain, so the original code runs on that
    chain's edges alone (same values, a few edges instead of the whole cluster)."""
    chain = [center]
    while parent[chain[-1]] != -1:
        chain.append(int(parent[chain[-1]]))
    local = {g: i for i, g in enumerate(sorted(chain))}            # local ids in name order
    keep = eidx[np.isin(src[eidx], np.array(chain))]               # stays in sub-graph order
    s = np.array([local[int(x)] for x in src[keep]], dtype=np.int64)
    d = np.array([local[int(x)] for x in dst[keep]], dtype=np.int64)
    arrs = ref.prepare_arrays(len(chain), s, d, w[keep])
    root = local[center]
    depths = ref.compute_depths(arrs, root)
    return ref.depth_reinforcement(arrs, depths), ref.branch_propagation(arrs, root)


def _full_cluster(c, label, eidx, src, dst, w, center, cluster_offset=0):
    """Every metric for one irregular cluster with the original per-cluster code."""
    nodes = np.flatnonzero(label == c)
    local = np.full(nodes.max() + 1, -1, np.int64)
    local[nodes] = np.arange(nodes.size)
    s, d, ww = local[src[eidx]], local[dst[eidx]], w[eidx]
    arrs = ref.prepare_arrays(nodes.size, s, d, ww)
    root = int(local[center])
    depths = ref.compute_depths(arrs, root)
    n = nodes.size
    if n <= DIAMETER_EXACT_LIMIT:
        sample = range(n)
    else:
        sample = np.random.default_rng(_SEED + int(c) + cluster_offset).choice(n, DIAMETER_SAMPLE, replace=False)
    diameter = max(ref.eccentricity(arrs, int(u)) for u in sample)
    inn = arrs["in_index"][root]
    rab = float(np.mean(ww[inn] > 0.1)) if inn.size else 0.0
    return (float(np.mean(ww > 0.1)), rab, float(np.mean(ww > 0)), float(ref.entropy(ww)),
            float(np.mean(np.abs(ww) > 0.3)), float(np.var(ww)), ref.depth_reinforcement(arrs, depths),
            ref.branch_propagation(arrs, root), len(inn) / max(1, n - 1), diameter)
