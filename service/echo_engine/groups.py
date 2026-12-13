"""
Echo chambers in chat groups (Telegram / WhatsApp style): the whole group is the unit.

In a group most messages are not explicit replies -- people just write the next message.
So every message is used, not only reply chains:

  1. who answers whom: an explicit reply (reply_to_message_id) when there is one;
     otherwise the most recent message by someone else, if it came shortly before (within
     10x the group's median gap between messages, clamped to 2-60 minutes). A message
     with neither starts a conversation. A reply to a message that is not in the data is
     not linked to anything.
  2. agreement of each answer with what it answers: the Persian keyword list
     (echo_engine/lexicon.py), the same rule as for reply threads.
  3. per group: how one-sided the answers are, and above all how the group treats
     dissent -- is it answered, pushed back, ignored (silence afterwards), do dissenters
     keep writing or fade out, does disagreement shrink over time, do a few people
     dominate, do the members split into camps (43 features, G_FEATURES).
  4. verdict: a LightGBM model trained on generated groups (tools/train_group_model.py)
     -> echo_chamber_score (probability) and is_echo_chamber.

Groups are independent, so they are processed in batches of whole groups that fit the
memory budget (ECHO_MEMORY_GB); the output is the same for any budget.

Output: the usual two files, one cluster per group, plus <anthology>_groups.json
(cluster -> group id, name, messages, members). The 16 metrics per cluster keep their
names; for groups they mean:
  node_count messages, edge_count answer links (explicit + inferred), density as before,
  diameter the longest answer chain, centrality the most active member's share of
  messages, AAR share of answers that agree, RAB share of the first answers in each
  conversation that agree, EI share of answers with a positive weight, entropy of
  strong-disagree / middle / strong-agree answers, homophily_index share of answers with
  |weight| > 0.3, depth_reinforcement correlation of depth with |weight| (>= 0),
  branch_propagation share of agreeing answers whose parent also agreed,
  tree_polarization variance of the answer weights.
Groups with fewer than 100 messages or 5 members are listed as skipped (too little data).
"""

from __future__ import annotations

import os
import shutil
import tempfile
import time

import numpy as np
import polars as pl
from numba import njit

from echo_engine.legacy_metrics import METRIC_ORDER, py_round3
from echo_engine.lexicon import AGREE_NO_CUE, NEGATED_REPLY
from echo_engine.writer import MetricsWriter, NodesWriter, _JsonLinesWriter, _json_strings

_MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
GROUP_MODEL_PATH = os.path.join(_MODEL_DIR, "echo_group_model.txt")
GROUP_MIN_MESSAGES, GROUP_MIN_MEMBERS = 100, 5
DECISION_THRESHOLD = 0.5
_B_PER_ROW = 220                        # bytes of RAM per message while a batch is processed
MISSING_PARENT = -2

G_FEATURES = [
    "log_messages", "log_members", "log_msgs_per_member", "explicit_share", "response_share",
    "agree_share", "cue_agree_share", "cue_disagree_share", "negated_share", "mean_w", "var_w",
    "strong_share", "pos_share", "dis_explicit_reply_rate", "agree_explicit_reply_rate", "suppression",
    "engaged_after_dis", "engaged_after_agree", "pushback", "support", "silence_after_dis",
    "dissenter_share", "minority_member_share", "minority_msg_share", "dissenter_exit", "dis_trend",
    "minority_trend", "top1_share", "top10_share", "gini", "camp_dominance", "cascade_mean", "cue_rate",
    "neg_rate", "log_conversations", "mean_depth_log", "rab", "depth_corr", "dissenter_persist",
    "uptake_dis", "uptake_agree", "uptake_gap", "dissenter_last_gap",
]
_NF = len(G_FEATURES)


@njit(cache=True, nogil=True)
def _group_pass(off, ts, mem, nmem, ep, ag, dg, ng, w, par, dep, F, extra):
    """Sorted messages (by group, time) -> answer links (par), their weights (w), depth,
    and per group the G_FEATURES row (F) + metric helpers (extra: edges, diameter, b1, b3,
    branch_propagation)."""
    nan = np.nan
    k = off.size - 1
    for g in range(k):
        a = off[g]
        b = off[g + 1]
        n = b - a
        M = nmem[g]
        if n == 0:
            continue
        # --- answer window from the group's own pace
        if n > 1:
            gaps = np.empty(n - 1)
            for i in range(a + 1, b):
                gaps[i - a - 1] = max(0, ts[i] - ts[i - 1])
            med = np.median(gaps)
        else:
            med = 60.0
        W = min(3600.0, max(120.0, 10.0 * med))
        kids_exp = np.zeros(n, np.int64)
        kids = np.zeros(n, np.int64)
        camp = np.ones(n, np.int8)
        run = np.zeros(n, np.int64)
        cnt = np.zeros(M, np.int64); first = np.full(M, -1, np.int64); last = np.zeros(M, np.int64)
        fdis = np.full(M, -1, np.int64); ndis = np.zeros(M, np.int64); nresp = np.zeros(M, np.int64)
        wsum = np.zeros(M); campsum = np.zeros(M, np.int64); after = np.zeros(M, np.int64)
        n_exp = 0; n_resp = 0; starters = 0; maxd = 0; dsum = 0.0
        s_w = 0.0; s_w2 = 0.0; agr = 0; cue_ag = 0; cue_dis = 0; negd = 0; strong = 0; pos = 0
        b1 = 0; b3 = 0; cue = 0; negsum = 0.0; run_sum = 0.0; cont = 0; agr_par = 0
        d1 = 0; d1a = 0
        sx = 0.0; sy = 0.0; sxx = 0.0; syy = 0.0; sxy = 0.0
        t1 = a + n // 3
        t2 = a + (2 * n) // 3
        r_first = 0; dis_first = 0; r_last = 0; dis_last = 0
        for i in range(a, b):
            m = mem[i]
            cnt[m] += 1
            if first[m] < 0:
                first[m] = i
            last[m] = i
            negsum += ng[i]
            e = ep[i]
            p = -1
            explicit = False
            if e >= a and e < i:
                p = e
                explicit = True
            elif e != -2:
                j = i - 1
                lim = max(a, i - 30)
                while j >= lim:
                    if ts[i] - ts[j] > W:
                        break
                    if mem[j] != m:
                        p = j
                        break
                    j -= 1
            par[i] = p
            if p < 0:
                dep[i] = 0
                w[i] = nan
                starters += 1
                camp[i - a] = 1 if campsum[m] >= 0 else -1
                campsum[m] += camp[i - a]
                continue
            dep[i] = dep[p] + 1
            if dep[i] > maxd:
                maxd = dep[i]
            A = ag[i]
            D = dg[i]
            if A + D > 0:
                x = (np.float64(A) - np.float64(D)) / (np.float64(A) + np.float64(D) + 0.5)
            else:
                x = NEGATED_REPLY if ng[i] > ng[p] else AGREE_NO_CUE
            w[i] = x
            n_resp += 1
            kids[p - a] += 1
            if explicit:
                n_exp += 1
                kids_exp[p - a] += 1
            nresp[m] += 1
            wsum[m] += x
            s_w += x
            s_w2 += x * x
            dsum += dep[i]
            ax = abs(x)
            sx += dep[i]; sy += ax; sxx += dep[i] * dep[i]; syy += ax * ax; sxy += dep[i] * ax
            if x > 0.1:
                agr += 1
                run[i - a] = run[p - a] + 1
                if w[p] == w[p] and w[p] > 0.1:
                    cont += 1
            if x >= 0.5:
                cue_ag += 1
            if x <= -0.5:
                cue_dis += 1
            if -0.5 < x < -0.1:
                negd += 1
            if ax > 0.3:
                strong += 1
            if ax >= 0.5:
                cue += 1
            if x > 0:
                pos += 1
            if x < -0.5:
                b1 += 1
            elif x > 0.5:
                b3 += 1
            run_sum += run[i - a]
            if dep[i] == 1:
                d1 += 1
                if x > 0.1:
                    d1a += 1
            c = camp[p - a]
            if x < -0.1:
                c = -c
                ndis[m] += 1
                if fdis[m] < 0:
                    fdis[m] = i
            camp[i - a] = c
            campsum[m] += c
            if i < t1:
                r_first += 1
                if x < -0.1:
                    dis_first += 1
            elif i >= t2:
                r_last += 1
                if x < -0.1:
                    dis_last += 1
        # --- how answers to dissent / agreement look, and the silence that follows
        rd = 0; rd_cue = 0; rd_dis = 0; rd_sup = 0; ra = 0; ra_cue = 0
        nd = 0; nd_exp = 0; na = 0; na_exp = 0; up_d = 0; up_a = 0
        sil_d = 0.0; sil_dn = 0; sil_a = 0.0; sil_an = 0
        for i in range(a, b):
            x = w[i]
            if x == x:
                if x < -0.1:
                    nd += 1
                    if kids_exp[i - a] > 0:
                        nd_exp += 1
                    if kids[i - a] > 0:
                        up_d += 1
                elif x >= 0.5:
                    na += 1
                    if kids_exp[i - a] > 0:
                        na_exp += 1
                    if kids[i - a] > 0:
                        up_a += 1
                if x < -0.1 or x >= 0.5:
                    j = i + 1
                    while j < b and j < i + 50 and mem[j] == mem[i]:
                        j += 1
                    if j < b and mem[j] != mem[i]:
                        gap = np.log1p(max(0, ts[j] - ts[i]))
                        if x < -0.1:
                            sil_d += gap; sil_dn += 1
                        else:
                            sil_a += gap; sil_an += 1
            p = par[i]
            if p >= 0 and w[p] == w[p]:
                y = w[i]
                if w[p] < -0.1:
                    rd += 1
                    if abs(y) >= 0.5:
                        rd_cue += 1
                    if y < -0.1:
                        rd_dis += 1
                    if y >= 0.5:
                        rd_sup += 1
                elif w[p] >= 0.5:
                    ra += 1
                    if abs(y) >= 0.5:
                        ra_cue += 1
            m = mem[i]
            if fdis[m] >= 0 and i > fdis[m]:
                after[m] += 1
        # --- members
        T0 = ts[a]
        T1 = ts[b - 1]
        dissenters = 0; exit_sum = 0.0; exit_n = 0; persist = 0
        judged = 0; minority = 0
        for m in range(M):
            if ndis[m] > 0:
                dissenters += 1
                if last[m] >= t2:
                    persist += 1
                if cnt[m] >= 2:
                    span = T1 - ts[first[m]]
                    r = (T1 - ts[fdis[m]]) / span if span > 0 else 0.0
                    expct = (cnt[m] - 1) * r
                    exit_sum += np.log((after[m] + 1.0) / (expct + 1.0))
                    exit_n += 1
        ld = 0.0; ldn = 0; lo_ = 0.0; lon = 0
        for m in range(M):
            if cnt[m] >= 3:
                pos_last = (last[m] - a) / n
                if ndis[m] > 0:
                    ld += pos_last; ldn += 1
                else:
                    lo_ += pos_last; lon += 1
        is_min = np.zeros(M, np.bool_)
        for m in range(M):
            if nresp[m] >= 3:
                judged += 1
                if wsum[m] / nresp[m] < 0:
                    minority += 1
                    is_min[m] = True
        min_msgs = 0; min_first = 0; min_last = 0
        for i in range(a, b):
            if is_min[mem[i]]:
                min_msgs += 1
                if i < t1:
                    min_first += 1
                elif i >= t2:
                    min_last += 1
        srt = np.sort(cnt)[::-1]
        top = max(1, int(np.ceil(0.1 * M)))
        topsum = 0
        for t in range(top):
            topsum += srt[t]
        gsum = 0.0
        asc = srt[::-1]
        for t in range(M):
            gsum += (2.0 * (t + 1) - M - 1) * asc[t]
        gini = gsum / (M * n) if M > 0 and n > 0 else 0.0
        plus = 0
        for m in range(M):
            if campsum[m] >= 0:
                plus += 1
        R = n_resp
        mean = s_w / R if R else nan
        f = F[g]
        f[0] = np.log(n); f[1] = np.log(max(M, 1)); f[2] = np.log(n / max(M, 1))
        f[3] = n_exp / n; f[4] = R / n
        f[5] = agr / R if R else nan; f[6] = cue_ag / R if R else nan; f[7] = cue_dis / R if R else nan
        f[8] = negd / R if R else nan; f[9] = mean; f[10] = s_w2 / R - mean * mean if R else nan
        f[11] = strong / R if R else nan; f[12] = pos / R if R else nan
        f[13] = nd_exp / nd if nd else nan; f[14] = na_exp / na if na else nan
        f[15] = f[14] - f[13] if nd and na else nan
        f[16] = rd_cue / rd if rd else nan; f[17] = ra_cue / ra if ra else nan
        f[18] = rd_dis / rd if rd else nan; f[19] = rd_sup / rd if rd else nan
        f[20] = sil_d / sil_dn - sil_a / sil_an if sil_dn and sil_an else nan
        f[21] = dissenters / M if M else nan
        f[22] = minority / judged if judged else nan
        f[23] = min_msgs / n
        f[24] = exit_sum / exit_n if exit_n else nan
        f[25] = (dis_last / r_last - dis_first / r_first) if r_last and r_first else nan
        f[26] = (min_last - min_first) / max(1, n // 3)
        f[27] = srt[0] / n if M else nan
        f[28] = topsum / n
        f[29] = gini
        f[30] = max(plus, M - plus) / M if M else nan
        f[31] = run_sum / R if R else nan
        f[32] = cue / R if R else nan
        f[33] = negsum / n
        f[34] = np.log1p(starters)
        f[35] = np.log1p(dsum / R) if R else nan
        f[36] = d1a / d1 if d1 else nan
        if R >= 2:
            vx = sxx - sx * sx / R
            vy = syy - sy * sy / R
            f[37] = (sxy - sx * sy / R) / np.sqrt(vx * vy) if vx > 0 and vy > 1e-18 else nan
        else:
            f[37] = nan
        f[38] = persist / dissenters if dissenters else nan
        f[39] = up_d / nd if nd else nan
        f[40] = up_a / na if na else nan
        f[41] = f[40] - f[39] if nd and na else nan
        f[42] = lo_ / lon - ld / ldn if ldn and lon else nan
        ex = extra[g]
        ex[0] = R; ex[1] = maxd; ex[2] = b1 / R if R else nan; ex[3] = b3 / R if R else nan
        ex[4] = cont / agr if agr else 0.0


def prepare(df: pl.DataFrame) -> tuple[pl.DataFrame, np.ndarray, np.ndarray]:
    """df (cluster, id, ts, sender, reply, agree_n, disagree_n, neg_n) for whole groups ->
    deduplicated, sorted by (cluster, ts, id), with member index (per group) and the
    explicit parent's row (-1 none, -2 a reply to a message not in the data)."""
    df = (df.unique(["cluster", "id"], keep="first").sort("cluster", "ts", "id")
          .with_columns(pl.col("sender").rank("dense").over("cluster").cast(pl.Int64).sub(1).alias("mem"))
          .with_row_index("row"))
    target = df.select("cluster", pl.col("id").alias("reply"), pl.col("row").alias("ep"))
    df = (df.join(target, on=["cluster", "reply"], how="left", maintain_order="left")
          .with_columns(pl.when(pl.col("ep").is_not_null()).then(pl.col("ep").cast(pl.Int64))
                        .when(pl.col("reply") >= 0).then(pl.lit(MISSING_PARENT, pl.Int64))
                        .otherwise(pl.lit(-1, pl.Int64)).alias("ep")))
    counts = df.group_by("cluster", maintain_order=True).agg(pl.len().alias("n"), pl.col("mem").max().alias("mm"))
    off = np.zeros(counts.height + 1, np.int64)
    np.cumsum(counts["n"].to_numpy(), out=off[1:])
    return df, off, (counts["mm"].to_numpy().astype(np.int64) + 1)


def group_features(df: pl.DataFrame):
    """-> (prepared df, offsets, cluster ids, features DataFrame, extra array)."""
    df, off, nmem = prepare(df)
    n = df.height
    k = off.size - 1
    w = np.empty(n); par = np.empty(n, np.int64); dep = np.empty(n, np.int64)
    F = np.full((k, _NF), np.nan); extra = np.full((k, 5), np.nan)
    _group_pass(off, df["ts"].to_numpy(), df["mem"].to_numpy(), nmem, df["ep"].to_numpy(),
                df["agree_n"].to_numpy(), df["disagree_n"].to_numpy(), df["neg_n"].to_numpy(),
                w, par, dep, F, extra)
    df = df.with_columns(pl.Series("w", w), pl.Series("par", par))   # answer weight (NaN: answers nothing), parent row
    clusters = df["cluster"].to_numpy()[off[:-1]] if k else np.zeros(0, np.int64)
    feats = pl.DataFrame(F, schema=G_FEATURES).with_columns(pl.col(c).fill_nan(None) for c in G_FEATURES)
    return df, off, clusters, nmem, feats, extra


def _load_model(path: str):
    if not os.path.exists(path):
        return None
    try:
        import lightgbm as lgb
        return lgb.Booster(model_file=path)
    except Exception:
        return None


def verdicts(feats: pl.DataFrame, model) -> tuple[np.ndarray, float, str]:
    if model is not None:
        return np.asarray(model.predict(feats.select(G_FEATURES).to_numpy().astype(np.float64))), \
            DECISION_THRESHOLD, "lightgbm"
    # fallback without the model: one-sided answers while dissent is ignored or fades
    agree = np.nan_to_num(feats["agree_share"].to_numpy(), nan=0.5)
    exit_ = np.nan_to_num(feats["dissenter_exit"].to_numpy())
    sil = np.nan_to_num(feats["silence_after_dis"].to_numpy())
    return agree - 0.1 * exit_ + 0.05 * sil, 0.8, "rule"


def metrics_table(clusters, n_msgs, n_members, feats, extra, prob, threshold) -> tuple[pl.DataFrame, np.ndarray]:
    analyzed = (n_msgs >= GROUP_MIN_MESSAGES) & (n_members >= GROUP_MIN_MEMBERS)
    echo = analyzed & (prob > threshold)
    f = lambda c: py_round3(np.nan_to_num(feats[c].to_numpy().astype(np.float64)))
    b1, b3 = np.nan_to_num(extra[:, 2]), np.nan_to_num(extra[:, 3])
    mid = np.clip(1 - b1 - b3, 0, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -sum(np.where(p > 0, p * np.log2(np.where(p > 0, p, 1)), 0.0) for p in (b1, mid, b3))
    m = np.nan_to_num(extra[:, 0]).astype(np.int64)
    var = np.nan_to_num(feats["var_w"].to_numpy().astype(np.float64))
    table = pl.DataFrame({
        "cluster": clusters, "analyzed": analyzed, "node_count": n_msgs, "edge_count": m,
        "density": py_round3(np.where(n_msgs > 1, m / np.maximum(n_msgs * (n_msgs - 1), 1), 0.0)),
        "diameter": np.nan_to_num(extra[:, 1]).astype(np.int64), "centrality": f("top1_share"),
        "AAR": f("agree_share"), "RAB": f("rab"), "EI": f("pos_share"), "entropy": py_round3(ent),
        "homophily_index": f("strong_share"),
        "depth_reinforcement": py_round3(np.clip(np.nan_to_num(feats["depth_corr"].to_numpy().astype(np.float64)), 0, None)),
        "branch_propagation": py_round3(np.nan_to_num(extra[:, 4])), "tree_polarization": py_round3(var),
        "echo_chamber_score": py_round3(prob), "echo_chamber_threshold": np.full(clusters.size, threshold),
        "is_echo_chamber": echo,
    }).select(["cluster", "analyzed", *METRIC_ORDER])
    return table, echo


# ------------------------------------------------------------------ the pipeline
def timeline_features(feats: pl.DataFrame, group_ids, analyzed, prob) -> pl.DataFrame:
    """The per-group table timeline.compute_timelines needs: group_id, analyzed,
    echo_chamber_score and G_FEATURES (rows in the order of `feats`)."""
    return feats.with_columns(pl.Series("group_id", group_ids).cast(pl.Utf8), pl.Series("analyzed", analyzed),
                              pl.Series("echo_chamber_score", np.asarray(prob, np.float64)))


def plan_groups(manifest: pl.DataFrame, chats: pl.DataFrame) -> pl.DataFrame:
    """One row per group (several exports of the same chat are one group), numbered in
    group-id order: cluster, group_id, name, rows (before duplicates are removed), gs."""
    rows = manifest.group_by("g").agg(pl.col("len").sum().alias("rows"))
    t = chats.join(rows, on="g", how="inner")
    groups = (t.sort("g").group_by("group_id", maintain_order=True)
              .agg(pl.col("name").drop_nulls().first(), pl.col("rows").sum(), pl.col("g"),
                   pl.col("file").n_unique().alias("files"))
              .with_columns(pl.col("group_id").cast(pl.Int64, strict=False).alias("_num"))
              .sort("_num", "group_id", nulls_last=True).drop("_num")
              .with_row_index("cluster").with_columns(pl.col("cluster").cast(pl.Int64)))
    return groups


def _batches(rows: np.ndarray, max_rows: int) -> list[tuple[int, int]]:
    out, a, acc = [], 0, 0
    for i, r in enumerate(rows):
        if acc and acc + r > max_rows:
            out.append((a, i))
            a, acc = i, 0
        acc += int(r)
    if a < rows.size:
        out.append((a, rows.size))
    return out


def process_groups(path: str, metrics_path: str, nodes_path: str, groups_path: str, tick, budget: int,
                   tmp_root: str | None = None, flat_cols: dict | None = None, workers: int = 6,
                   reports_path: str | None = None, timeline_path: str | None = None,
                   timeline_unit: str = "auto") -> dict:
    # timeline_path: also write each group's echo score per time slot there (timeline.py)
    from echo_engine.report import ReportsWriter, group_reports
    from echo_engine import timeline as TL
    from echo_engine import chat_export as tg
    tmp = tempfile.mkdtemp(prefix="echo_groups_", dir=tmp_root)
    try:
        if flat_cols is None:
            manifest, chats = tg.ingest_exports(path, tmp, workers=workers)
        else:
            manifest, chats = tg.ingest_flat(path, flat_cols, tmp)
        tick("read_csv")
        groups = plan_groups(manifest, chats)
        k = groups.height
        g2c = groups.select("cluster", "g").explode("g", empty_as_null=True)
        part_of = manifest.join(g2c, on="g").select("cluster", "part").unique()
        max_rows = max(100_000, budget // _B_PER_ROW)
        plan = _batches(groups["rows"].to_numpy(), max_rows)
        model = _load_model(GROUP_MODEL_PATH)
        echo_all = np.zeros(k, np.bool_)
        gid = groups["group_id"]
        mw, nw = MetricsWriter(metrics_path), NodesWriter(nodes_path)
        gw = _JsonLinesWriter(groups_path, b"{\n", b"}", b"{}")
        rw = ReportsWriter(reports_path) if reports_path else None
        skipped_c, skipped_n = [], []
        timelines = {}
        n_total = e_total = 0
        method = "lightgbm" if model is not None else "rule"
        tick("number_nodes")
        t_feat = t_write = 0.0
        for a, b in plan:
            t0 = time.time()
            parts = part_of.filter(pl.col("cluster").is_between(a, b - 1))["part"].unique().sort().to_list()
            sub = g2c.filter(pl.col("cluster").is_between(a, b - 1))
            df = (pl.scan_parquet(parts).join(sub.lazy(), on="g", how="inner")
                  .select("cluster", "id", "ts", "sender", "reply", "agree_n", "disagree_n", "neg_n")
                  .collect(engine="streaming"))
            df, off, clusters, nmem, feats, extra = group_features(df)
            del_cols = ["sender", "reply", "agree_n", "disagree_n", "neg_n", "ep", "row", "par"]
            df = df.drop(del_cols)
            n_msgs = np.diff(off)
            prob, threshold, method = verdicts(feats, model)
            table, echo = metrics_table(clusters, n_msgs, nmem, feats, extra, prob, threshold)
            echo_all[clusters] = echo
            if timeline_path:
                timelines.update(TL.compute_timelines(
                    df.select(gid.gather(df["cluster"]).alias("group_id"), "ts", "w"),
                    timeline_features(feats, gid.gather(clusters), table["analyzed"], prob), model, timeline_unit))
            t1 = time.time()
            t_feat += t1 - t0
            mw.add_analyzed(table)
            if rw is not None:
                rw.add_reports(group_reports(table, feats, nmem))
            sk = ~table["analyzed"].to_numpy()
            skipped_c.append(clusters[sk]); skipped_n.append(n_msgs[sk])
            names = df.select(pl.format("{}_{}", gid.gather(df["cluster"]).alias("x"), pl.col("id"))
                              ).to_series()
            nw.add_nodes(names, df["cluster"].to_numpy(), echo_all)
            info = groups.slice(a, b - a)
            nm = np.zeros(b - a, np.int64)
            nm[clusters - a] = nmem
            nn = np.zeros(b - a, np.int64)
            nn[clusters - a] = n_msgs
            gw.add(pl.DataFrame({"c": info["cluster"], "gid": _json_strings(info["group_id"]),
                                 "name": _json_strings(info["name"].fill_null("")), "n": nn, "m": nm,
                                 "f": info["files"]})
                   .select(pl.format('  "{}": {{\n    "group_id": {},\n    "name": {},\n    "messages": {},\n'
                                     '    "members": {},\n    "export_files": {}\n  }}',
                                     "c", "gid", "name", "n", "m", "f")).to_series())
            n_total += df.height
            e_total += int(np.nan_to_num(extra[:, 0]).sum())
            t_write += time.time() - t1
            del df
        tick("metrics")
        if skipped_c:
            c = np.concatenate(skipped_c)
            mw.add_skipped(c, np.concatenate(skipped_n))
        mw.close(); nw.close(); gw.close()
        if rw is not None:
            rw.close()
        if timeline_path:
            TL.write_timeline(timeline_path, timelines, timeline_unit)
        tick("write_json")
        return {"n": n_total, "E": e_total, "k": k,
                "info": {"method": method, "echo_clusters": int(echo_all.sum()), "batches": len(plan),
                         "groups_path": groups_path, "timeline_path": timeline_path, "features_seconds": round(t_feat, 2),
                         "write_seconds": round(t_write, 2)}}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def group_table(path: str, tmp_root: str | None = None, flat_cols: dict | None = None) -> pl.DataFrame:
    """For training/benchmarking: one row per group -- group_id, messages, members and
    G_FEATURES (the service's own code path)."""
    from echo_engine import chat_export as tg
    tmp = tempfile.mkdtemp(prefix="echo_groups_", dir=tmp_root)
    try:
        if flat_cols is None:
            manifest, chats = tg.ingest_exports(path, tmp)
        else:
            manifest, chats = tg.ingest_flat(path, flat_cols, tmp)
        groups = plan_groups(manifest, chats)
        g2c = groups.select("cluster", "g").explode("g", empty_as_null=True)
        df = (pl.scan_parquet(manifest["part"].unique().to_list()).join(g2c.lazy(), on="g")
              .select("cluster", "id", "ts", "sender", "reply", "agree_n", "disagree_n", "neg_n").collect())
        _, off, clusters, nmem, feats, _ = group_features(df)
        return pl.concat([pl.DataFrame({"group_id": groups["group_id"].gather(clusters), "messages": np.diff(off),
                                        "members": nmem}), feats], how="horizontal")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
