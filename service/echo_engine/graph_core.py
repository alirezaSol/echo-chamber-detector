"""
Graph structure without a graph object.

Everything the echo-chamber output needs from "the graph" is computed from three flat
arrays -- source index, destination index, weight -- with vectorized Polars/NumPy and a
few compiled (Numba) loops:

  * node numbering: node names sorted exactly like Python's sorted() (byte order of
    UTF-8 = code point order), index = position;
  * clusters: weakly connected components by union-find, numbered in order of each
    cluster's smallest node index -- the same numbering NetworKit's
    WeaklyConnectedComponents gives the original code;
  * reply-tree structure: each node's parent (its single out-neighbour), depth, and
    flags for nodes that break the tree shape (two different parents, or a cycle).
    Clusters made only of tree-shaped nodes ("forest" clusters, i.e. normal reply
    threads) get every metric vectorized; the rest fall back to an exact BFS.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from numba import njit

INVALID_IDS = ["None", "nan", "null", "", "NaN"]          # the original skips these ids
REQUIRED = ("source", "destination", "weight")


# ---------------------------------------------------------------- reading
def _as_text(name: str, dtype) -> pl.Expr:
    """str() of each value, like the original's str(src_data[i])."""
    col = pl.col(name)
    if dtype == pl.Utf8 or dtype == pl.String:
        return col
    if dtype == pl.Boolean:
        return pl.when(col).then(pl.lit("True")).otherwise(pl.lit("False")).cast(pl.Utf8)
    if dtype.is_float():
        return col.map_elements(lambda x: str(x), return_dtype=pl.Utf8)    # rare; exact Python str()
    return col.cast(pl.Utf8)


ALIASES = {"id": "source", "replied_to_id": "destination", "agreement_level": "weight", "message": "text"}


def input_kind(csv_path: str) -> str:
    """"weight" (agreement given as a number, the original contract) or "text" (raw
    message text; agreement is computed with the Persian keyword list)."""
    cols = {ALIASES.get(c, c) for c in pl.scan_csv(csv_path).collect_schema()}
    if "weight" in cols or "text" not in cols:
        return "weight"
    return "text"


def _scan_renamed(csv_path: str) -> tuple[pl.LazyFrame, dict]:
    lf = pl.scan_csv(csv_path)
    schema = lf.collect_schema()
    ren = {c: ALIASES[c] for c in schema if c in ALIASES and ALIASES[c] not in schema}
    if ren:
        lf = lf.rename(ren)
        schema = lf.collect_schema()
    return lf, schema


def scan_text_messages(csv_path: str) -> pl.LazyFrame:
    """Text input -> LazyFrame(src, dst (null for thread roots / invalid parents),
    agree_n, disagree_n, neg_n): the text is reduced to three counts while reading."""
    from echo_engine.lexicon import cue_counts
    lf, schema = _scan_renamed(csv_path)
    missing = [c for c in ("source", "destination", "text") if c not in schema]
    if missing:
        raise ValueError(f"CSV is missing column(s) {missing}; expected source, destination, text "
                         f"(or source, destination, weight)")
    src = _as_text("source", schema["source"])
    dst = _as_text("destination", schema["destination"])
    return lf.select(
        src.alias("src"),
        pl.when(dst.is_null() | dst.is_in(INVALID_IDS)).then(None).otherwise(dst).alias("dst"),
        *cue_counts(pl.col("text").cast(pl.Utf8)),
    ).filter(pl.col("src").is_not_null() & ~pl.col("src").is_in(INVALID_IDS))


def scan_edges(csv_path: str) -> pl.LazyFrame:
    """CSV -> LazyFrame(src: str, dst: str, w: f64) in file order, invalid rows dropped.
    Same column contract as the original: `source`, `destination`, `weight`."""
    lf, schema = _scan_renamed(csv_path)           # same type inference as the original read
    missing = [c for c in REQUIRED if c not in schema]
    if missing:
        raise ValueError(f"CSV is missing column(s) {missing}; expected {list(REQUIRED)}")
    return lf.select(
        _as_text("source", schema["source"]).alias("src"),
        _as_text("destination", schema["destination"]).alias("dst"),
        pl.col("weight").cast(pl.Float64).fill_null(1.0).alias("w"),
    ).filter(pl.col("src").is_not_null() & pl.col("dst").is_not_null()
             & ~pl.col("src").is_in(INVALID_IDS) & ~pl.col("dst").is_in(INVALID_IDS))


def read_edges(csv_path: str) -> pl.DataFrame:
    return scan_edges(csv_path).collect()


def rank_strings(s: pl.Series) -> tuple[pl.Series, np.ndarray]:
    """-> (sorted unique values, position of each value of `s` in that sorted list).
    Sorted order = byte order of UTF-8 = Python's sorted().

    Fast path: de-duplicate on a 64-bit hash of each id (numbers, not text), sort only the
    unique ids, look rows up by hash, then check every row's id equals the id kept for its
    hash. A hash collision (two different ids, same hash) fails that check and the exact
    text-only path runs instead."""
    both = pl.DataFrame({"s": s}).with_columns(pl.col("s").hash().alias("h"))
    reps = both.unique("h", keep="any").sort("s").with_row_index("i")
    m = both.join(reps, on="h", how="left", maintain_order="left")
    if (m["s"] == m["s_right"]).all():
        return reps["s"], m["i"].to_numpy()
    return s.unique().sort(), s.rank("dense").to_numpy() - 1      # hash collision: exact


def encode_nodes(edges: pl.DataFrame) -> tuple[pl.Series, np.ndarray, np.ndarray]:
    """-> (sorted unique node names, src index, dst index); index = position in sorted
    order (byte order = Python's sorted())."""
    e = edges.height
    names, idx_all = rank_strings(pl.concat([edges["src"], edges["dst"]]))
    idx = np.int32 if names.len() < 2**31 else np.int64
    return names, idx_all[:e].astype(idx), idx_all[e:].astype(idx)


# ---------------------------------------------------------------- compiled kernels
@njit(cache=True)
def _find(parent, x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


@njit(cache=True)
def weak_components(n, src, dst):
    """Union-find over the edges -> cluster id per node, numbered by smallest node index."""
    parent = np.arange(n)
    for i in range(src.size):
        a = _find(parent, src[i])
        b = _find(parent, dst[i])
        if a != b:
            if a < b:
                parent[b] = a
            else:
                parent[a] = b
    label = np.empty(n, np.int64)
    comp_of_root = np.full(n, -1, np.int64)
    k = 0
    for i in range(n):
        r = _find(parent, i)
        if comp_of_root[r] == -1:
            comp_of_root[r] = k
            k += 1
        label[i] = comp_of_root[r]
    return label, k


@njit(cache=True)
def tree_structure(n, src, dst):
    """parent[u] = the single out-neighbour of u (-1 if none); irregular[u] = True when u
    has two different out-neighbours or sits on a cycle; depth[u] = hops to the root
    (only meaningful for regular nodes)."""
    parent = np.full(n, -1, np.int64)
    irregular = np.zeros(n, np.bool_)
    for i in range(src.size):
        u, v = src[i], dst[i]
        if u == v:
            irregular[u] = True
        elif parent[u] == -1:
            parent[u] = v
        elif parent[u] != v:
            irregular[u] = True
    depth = np.full(n, -1, np.int64)
    state = np.zeros(n, np.int8)          # 0 new, 1 on current path, 2 done
    stack = np.empty(n, np.int64)
    for s in range(n):
        if state[s] == 2:
            continue
        top = 0
        u = s
        while u != -1 and state[u] == 0:
            state[u] = 1
            stack[top] = u
            top += 1
            u = parent[u]
        if u != -1 and state[u] == 1:     # walked into the current path: a cycle
            j = top - 1
            while j >= 0:
                irregular[stack[j]] = True
                if stack[j] == u:
                    break
                j -= 1
            base = 0
        else:
            base = depth[u] + 1 if u != -1 else 0
        while top > 0:
            top -= 1
            x = stack[top]
            depth[x] = base
            base += 1
            state[x] = 2
    return parent, irregular, depth


@njit(cache=True)
def components_inplace(src, dst, out):
    """weak_components with one array: `out` (length n, pre-filled with 0..n-1, may be a
    disk-backed memmap) is the union-find forest and ends up holding each node's cluster
    id, numbered by smallest node index exactly like weak_components. Works because the
    smaller root always wins, so parent[x] <= x and every root is its cluster's smallest
    node. Returns the number of clusters."""
    for i in range(src.size):
        a = _find(out, src[i])
        b = _find(out, dst[i])
        if a != b:
            if a < b:
                out[b] = a
            else:
                out[a] = b
    n = out.size
    for i in range(n):                      # parents come first: one pass flattens to roots
        out[i] = out[out[i]]
    k = 0
    for i in range(n):
        r = out[i]
        if r == i:
            out[i] = k
            k += 1
        else:
            out[i] = out[r]                 # r < i already holds its cluster id
    return k
