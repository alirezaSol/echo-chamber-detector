"""
Bounded-memory ("chunked") pipeline: same output files, byte for byte, as the in-memory
path, for inputs too big for the machine's RAM.

Memory use is set by a budget (ECHO_MEMORY_GB, default 6) instead of by the input size.
Big arrays live in temporary files on disk (numpy memmaps, which the OS pages in and out),
and every step that needs real RAM works on one slice at a time:

  1. read     CSV -> one Parquet file, streamed (the CSV is never fully in memory).
  2. number   message ids are split into ranges of the sorted order ("buckets", chosen
              from a sample); each bucket is sorted on its own, so bucket after bucket
              gives the same global numbering as sorting everything at once.
  3. threads  union-find over the numbered edges, in place, in one disk-backed array.
  4. batches  threads are grouped into batches of consecutive thread ids that fit the
              budget; nodes and edges are counting-sorted into batch order (stable, so
              file order inside each thread is kept).
  5. metrics  each batch runs the normal in-memory code (legacy or v2) on its own threads
              -- every metric depends only on the thread's own messages -- and its rows
              go straight to the metrics file.
  6. nodes    the nodes file is written bucket by bucket, in sorted-name order.

Needs free disk for the temporary files: roughly 3x the input CSV plus the output.
"""

from __future__ import annotations

import glob
import os
import shutil
import tempfile
import time

import numpy as np
import polars as pl
from numba import njit

from echo_engine import graph_core as gc
from echo_engine.legacy_metrics import MIN_CLUSTER_SIZE, compute_legacy_metrics
from echo_engine.lexicon import edge_weights, fill_node_neg
from echo_engine.v2 import _load_model, compute_v2_metrics, model_path_for
from echo_engine.report import ReportsWriter, thread_reports
from echo_engine.writer import MetricsWriter, NodesWriter

# bytes of RAM per unit of work, measured (see README "Memory"): reading a slice of rows,
# sorting one bucket of ids, computing metrics for one batch of nodes+edges
_B_PER_SLICE_ROW = 320
_B_PER_BUCKET_ID = 220
_B_PER_BATCH_ITEM = 260
_SAMPLE = 2_000_000


def budget_bytes() -> int:
    return int(float(os.environ.get("ECHO_MEMORY_GB", "6")) * 2**30)


def estimate_in_memory_bytes(csv_path: str) -> int:
    """Peak RAM of the in-memory path, from the file size and the average row length."""
    size = os.path.getsize(csv_path)
    with open(csv_path, "rb") as f:
        head = f.read(1 << 20)
    rows_in_head = max(1, head.count(b"\n") - 1)
    per_row = max(8.0, len(head) / rows_in_head) if size > len(head) else max(8.0, size / rows_in_head)
    rows = size / per_row
    return int(rows * (120 + 3 * per_row))


def _flush(*arrays) -> None:
    """Write dirty pages of disk-backed arrays to disk now, so the OS can drop them from
    RAM at once instead of counting them against the process until it runs out."""
    for a in arrays:
        if isinstance(a, np.memmap):
            a.flush()


def _memmap(folder: str, name: str, dtype, n: int) -> np.ndarray:
    if n == 0:
        return np.zeros(0, dtype)
    return np.memmap(os.path.join(folder, name), dtype=dtype, mode="w+", shape=(n,))


@njit(cache=True)
def _cluster_counts(label, src, k):
    nodes = np.zeros(k, np.int64)
    edges = np.zeros(k, np.int64)
    for i in range(label.size):
        nodes[label[i]] += 1
    for i in range(src.size):
        edges[label[src[i]]] += 1
    return nodes, edges


@njit(cache=True)
def _plan_batches(nodes, edges, cap):
    """Consecutive cluster ranges whose nodes+edges stay under `cap` (a single bigger
    cluster gets a batch of its own). -> batch start per batch (+ end), batch of cluster."""
    k = nodes.size
    of = np.empty(k, np.int32)
    starts = [0]
    acc = 0
    b = 0
    for c in range(k):
        cost = nodes[c] + edges[c]
        if acc > 0 and acc + cost > cap:
            b += 1
            starts.append(c)
            acc = 0
        acc += cost
        of[c] = b
    starts.append(k)
    return np.array(starts, np.int64), of


@njit(cache=True)
def _batch_offsets(per_cluster, starts):
    nb = starts.size - 1
    off = np.zeros(nb + 1, np.int64)
    for j in range(nb):
        t = 0
        for c in range(starts[j], starts[j + 1]):
            t += per_cluster[c]
        off[j + 1] = off[j] + t
    return off


@njit(cache=True)
def _layout_nodes(label, batch_of, node_off, cur, a, b, local_of, lab_out):
    """Sequential pass over nodes a..b-1 (cur = next free slot per batch, carried between
    calls): nodes grouped by batch (index order inside a batch, so names keep their sorted
    order); local_of[node] = its position inside its batch."""
    for i in range(a, b):
        c = label[i]
        b = batch_of[c]
        p = cur[b]
        cur[b] += 1
        local_of[i] = p - node_off[b]
        lab_out[p] = c


@njit(cache=True)
def _layout_edges(src, dst, w, label, batch_of, cur, a, b, local_of, s_out, d_out, w_out):
    """Sequential pass over edges a..b-1: edges grouped by batch (file order inside a
    batch), already renumbered to batch-local node ids -- each batch is then one
    contiguous block."""
    for i in range(a, b):
        b = batch_of[label[src[i]]]
        p = cur[b]
        cur[b] += 1
        s_out[p] = local_of[src[i]]
        d_out[p] = local_of[dst[i]]
        w_out[p] = w[i]


def process_chunked(csv_path: str, metrics_path: str, nodes_path: str, mode: str, tick,
                    tmp_root: str | None = None, budget: int | None = None, kind: str = "weight",
                    reports_path: str | None = None) -> dict:
    budget = budget or budget_bytes()
    slice_rows = max(10_000, budget // _B_PER_SLICE_ROW)
    bucket_ids = max(10_000, budget // _B_PER_BUCKET_ID)
    batch_cap = max(10_000, budget // _B_PER_BATCH_ITEM)
    tmp = tempfile.mkdtemp(prefix="echo_chunked_", dir=tmp_root or os.environ.get("ECHO_TMP_DIR")
                           or os.path.dirname(os.path.abspath(metrics_path)))
    try:
        return _run(csv_path, metrics_path, nodes_path, mode, tick, tmp, slice_rows, bucket_ids, batch_cap, kind,
                    reports_path)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _run(csv_path, metrics_path, nodes_path, mode, tick, tmp, slice_rows, bucket_ids, batch_cap, kind,
         reports_path=None):
    # 1. read: CSV -> Parquet, streamed (text input: reduced to keyword counts on the way)
    edges_pq = os.path.join(tmp, "edges.parquet")
    roots_pq = os.path.join(tmp, "roots.parquet")
    text = kind == "text"
    if text:
        msgs_pq = os.path.join(tmp, "messages.parquet")
        gc.scan_text_messages(csv_path).sink_parquet(msgs_pq, compression="lz4")
        pl.scan_parquet(msgs_pq).filter(pl.col("dst").is_not_null()).sink_parquet(edges_pq, compression="lz4")
        pl.scan_parquet(msgs_pq).filter(pl.col("dst").is_null()).select("src", "neg_n") \
            .sink_parquet(roots_pq, compression="lz4")
        os.remove(msgs_pq)
        R = pl.scan_parquet(roots_pq).select(pl.len()).collect().item()
    else:
        gc.scan_edges(csv_path).sink_parquet(edges_pq, compression="lz4")
        R = 0
    E = pl.scan_parquet(edges_pq).select(pl.len()).collect().item()
    w_all = _memmap(tmp, "w.f64", np.float64, E)
    if text:
        agree_e = _memmap(tmp, "agree", np.uint16, E)
        disagree_e = _memmap(tmp, "disagree", np.uint16, E)
        neg_e = _memmap(tmp, "neg", np.int32, E)
    tick("read_csv")

    # 2. number the ids: sample -> bucket boundaries -> bucket files -> sorted names
    step = max(1, (2 * E) // _SAMPLE)
    sample = pl.concat([pl.scan_parquet(edges_pq).select(pl.col(c).gather_every(step)).collect().to_series()
                        for c in ("src", "dst")]).sort() if E else pl.Series([], dtype=pl.Utf8)
    n_buckets = max(1, -(-2 * E // bucket_ids))
    splitters = sample.gather([sample.len() * j // n_buckets for j in range(1, n_buckets)]).unique().sort() \
        if sample.len() else pl.Series([], dtype=pl.Utf8)
    n_buckets = splitters.len() + 1
    pos_t = pl.UInt32 if 2 * E < 2**32 else pl.Int64
    bdir = os.path.join(tmp, "buckets")
    os.makedirs(bdir)
    for si, a in enumerate(range(0, E, slice_rows)):
        df = pl.scan_parquet(edges_pq).slice(a, slice_rows).collect()
        L = df.height
        if text:
            agree_e[a:a + L] = df["agree_n"].to_numpy()
            disagree_e[a:a + L] = df["disagree_n"].to_numpy()
            neg_e[a:a + L] = df["neg_n"].to_numpy()
            _flush(agree_e, disagree_e, neg_e)
        else:
            w_all[a:a + L] = df["w"].to_numpy()
            _flush(w_all)
        ids = pl.concat([df["src"], df["dst"]])
        pos = pl.concat([pl.int_range(a, a + L, eager=True, dtype=pos_t),
                         pl.int_range(E + a, E + a + L, eager=True, dtype=pos_t)])
        del df
        part = pl.DataFrame({"id": ids, "pos": pos,
                             "b": splitters.search_sorted(ids, side="right") if splitters.len()
                             else pl.zeros(ids.len(), pl.UInt32, eager=True)})
        del ids, pos
        for (b,), g in part.partition_by("b", as_dict=True, include_key=False).items():
            g.write_parquet(os.path.join(bdir, f"b{b:06d}_s{si:06d}.parquet"), compression="lz4")
        del part
    for si, a in enumerate(range(0, R, slice_rows)):           # root rows: only their negations
        r = pl.scan_parquet(roots_pq).slice(a, slice_rows).collect()
        r = r.with_columns(b=splitters.search_sorted(r["src"], side="right") if splitters.len()
                           else pl.zeros(r.height, pl.UInt32, eager=True))
        for (b,), g in r.partition_by("b", as_dict=True, include_key=False).items():
            g.write_parquet(os.path.join(bdir, f"r{b:06d}_s{si:06d}.parquet"), compression="lz4")
        del r
    root_hits = []
    idx_t = np.int32 if 2 * E < 2**31 else np.int64
    idx_all = _memmap(tmp, "idx", idx_t, 2 * E)
    names_dir = os.path.join(tmp, "names")
    os.makedirs(names_dir)
    name_files, n = [], 0
    for b in range(n_buckets):
        files = sorted(glob.glob(os.path.join(bdir, f"b{b:06d}_s*.parquet")))
        if not files:
            continue
        g = pl.read_parquet(files)
        names_b, local = gc.rank_strings(g["id"])
        idx_all[g["pos"].to_numpy()] = (local + n).astype(idx_t)
        _flush(idx_all)
        rfiles = sorted(glob.glob(os.path.join(bdir, f"r{b:06d}_s*.parquet")))
        if rfiles:
            hit = pl.read_parquet(rfiles).join(pl.DataFrame({"src": names_b, "i": np.arange(names_b.len()) + n}),
                                               on="src", how="inner", maintain_order="left")
            root_hits.append(hit.unique("i", keep="first", maintain_order=True).select("i", "neg_n"))
            for f in rfiles:
                os.remove(f)
        path = os.path.join(names_dir, f"n{b:06d}.parquet")
        pl.DataFrame({"s": names_b}).write_parquet(path, compression="lz4")
        name_files.append((path, n, names_b.len()))
        n += names_b.len()
        del g, names_b, local
        for f in files:
            os.remove(f)
    src, dst = idx_all[:E], idx_all[E:]
    os.remove(edges_pq)
    if text:                                                   # keyword weights, now that ids are numbers
        node_neg = _memmap(tmp, "node_neg", np.int32, n)
        node_neg[:] = -1
        fill_node_neg(src, neg_e, node_neg)
        for h in root_hits:
            i, g = h["i"].to_numpy(), h["neg_n"].to_numpy().astype(np.int32)
            unset = node_neg[i] < 0
            node_neg[i[unset]] = g[unset]
        for a in range(0, E, slice_rows):
            b = min(E, a + slice_rows)
            out = np.empty(b - a)
            edge_weights(agree_e[a:b], disagree_e[a:b], neg_e[a:b], src[a:b], dst[a:b], node_neg, out)
            w_all[a:b] = out
            _flush(w_all)
        del node_neg, agree_e, disagree_e, neg_e, root_hits
        for f in ("node_neg", "agree", "disagree", "neg"):
            if os.path.exists(os.path.join(tmp, f)):
                os.remove(os.path.join(tmp, f))
    tick("number_nodes")

    # 3. threads: union-find in one disk-backed array
    lab_t = np.int32 if n < 2**31 else np.int64
    label = _memmap(tmp, "label", lab_t, n)
    for a in range(0, n, slice_rows):
        label[a:a + slice_rows] = np.arange(a, min(n, a + slice_rows), dtype=lab_t)
    k = int(gc.components_inplace(src, dst, label)) if n else 0
    _flush(label)
    tick("clusters")

    # 4. batches of consecutive threads; nodes and edges counting-sorted into batch order
    node_cnt, edge_cnt = _cluster_counts(label, src, k)
    starts, batch_of = _plan_batches(node_cnt, edge_cnt, batch_cap)
    nb = starts.size - 1
    node_off = _batch_offsets(node_cnt, starts)
    edge_off = _batch_offsets(edge_cnt, starts)
    local_of = _memmap(tmp, "local_of", lab_t, n)
    lab_b = _memmap(tmp, "lab_b", lab_t, n)
    cur = node_off[:-1].copy()
    for a in range(0, n, slice_rows):
        _layout_nodes(label, batch_of, node_off, cur, a, min(n, a + slice_rows), local_of, lab_b)
        _flush(local_of, lab_b)
    s_b = _memmap(tmp, "s_b", lab_t, E)
    d_b = _memmap(tmp, "d_b", lab_t, E)
    w_b = _memmap(tmp, "w_b", np.float64, E)
    cur = edge_off[:-1].copy()
    for a in range(0, E, slice_rows):
        _layout_edges(src, dst, w_all, label, batch_of, cur, a, min(E, a + slice_rows), local_of, s_b, d_b, w_b)
        _flush(s_b, d_b, w_b)
    del local_of, src, dst, w_all, idx_all
    for f in ("local_of", "idx", "w.f64"):
        if os.path.exists(os.path.join(tmp, f)):
            os.remove(os.path.join(tmp, f))
    tick("tree_structure")

    # 5. metrics, batch by batch, written as they come
    echo_all = np.zeros(k, np.bool_)
    model = _load_model(model_path_for(kind)) if mode == "v2" else None
    mw = MetricsWriter(metrics_path)
    rw = ReportsWriter(reports_path) if reports_path and mode == "v2" else None
    info: dict = {}
    prof = {"gather": 0.0, "tree": 0.0, "metrics": 0.0, "write": 0.0}
    for j in range(nb):
        t0 = time.time()
        c0, c1 = int(starts[j]), int(starts[j + 1])
        e0, e1 = edge_off[j], edge_off[j + 1]
        s = np.asarray(s_b[e0:e1], dtype=np.int32)
        d = np.asarray(d_b[e0:e1], dtype=np.int32)
        w = np.array(w_b[e0:e1])
        lab = np.asarray(lab_b[node_off[j]:node_off[j + 1]], dtype=np.int64) - c0
        nl, kb = lab.size, c1 - c0
        t1 = time.time()
        prof["gather"] += t1 - t0
        parent, irregular, depth = gc.tree_structure(nl, s, d)
        t2 = time.time()
        prof["tree"] += t2 - t1
        if mode == "legacy":
            res = compute_legacy_metrics(nl, s, d, w, lab, kb, parent, irregular, depth, cluster_offset=c0)
            table, echo, part = res.table, res.echo, {**res.stats, "method": "legacy rule"}
        else:
            table, echo, part, feats = compute_v2_metrics(nl, s, d, w, lab, kb, parent, irregular, depth,
                                                          cluster_offset=c0, model=model)
        t3 = time.time()
        prof["metrics"] += t3 - t2
        mw.add_analyzed(table)
        if rw is not None:
            rw.add_reports(thread_reports(table, feats))
        prof["write"] += time.time() - t3
        echo_all[c0:c1] = echo
        for key, v in part.items():
            info[key] = info.get(key, 0) + v if isinstance(v, (int, np.integer)) else v
        del table, parent, irregular, depth, s, d, w, lab
    small = np.flatnonzero(node_cnt < MIN_CLUSTER_SIZE)
    mw.add_skipped(small, node_cnt[small])
    mw.close()
    if rw is not None:
        rw.close()
    info["batches"] = nb
    info["batch_profile"] = {key: round(v, 2) for key, v in prof.items()}
    tick("metrics")

    # 6. nodes file, bucket by bucket in sorted-name order
    node_echo = np.zeros(k, np.bool_) if mode == "legacy" else echo_all
    nw = NodesWriter(nodes_path)
    for path, off, cnt in name_files:
        nw.add_nodes(pl.read_parquet(path)["s"], label[off:off + cnt], node_echo)
    nw.close()
    tick("write_json")
    info["echo_clusters"] = int(echo_all.sum())
    info["engine"] = "chunked"
    return {"n": n, "E": E, "k": k, "info": info}
