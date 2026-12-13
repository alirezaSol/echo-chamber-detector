"""
Exact copies of the original per-cluster calculations (cognitive/algorithms/graph_processing/
graph_builder.py, SocialNetworkProcessor *_array helpers), kept verbatim in behaviour.

The fast engine never runs these for ordinary clusters. They are used only where the
vectorized path could differ from the original in the last bit:
  * clusters that are not simple reply trees (a node replying to two different messages,
    or a cycle) -- their depths/diameter need a real BFS;
  * the ancestor chain of a cluster "center" that is not the thread root;
  * the rare clusters whose float32 variance or score sits right on a rounding or
    threshold boundary.
"""

from __future__ import annotations

from collections import deque

import numpy as np


def prepare_arrays(n: int, src: np.ndarray, dst: np.ndarray, w32: np.ndarray) -> dict:
    """Same structure as the original _prepare_cluster_arrays (local node ids 0..n-1,
    edges already in the original subgraph order)."""
    out_index = [np.array([], dtype=np.int64) for _ in range(n)]
    in_index = [np.array([], dtype=np.int64) for _ in range(n)]
    if src.size:
        order_src = np.argsort(src)
        src_sorted = src[order_src]
        unique_src, first_idx, counts = np.unique(src_sorted, return_index=True, return_counts=True)
        for u, first, count in zip(unique_src, first_idx, counts):
            out_index[u] = order_src[first:first + count]
        order_dst = np.argsort(dst)
        dst_sorted = dst[order_dst]
        unique_dst, first_idx, counts = np.unique(dst_sorted, return_index=True, return_counts=True)
        for v, first, count in zip(unique_dst, first_idx, counts):
            in_index[v] = order_dst[first:first + count]
    return {"n": n, "src": src, "dst": dst, "w": w32, "out_index": out_index, "in_index": in_index}


def compute_depths(arrs: dict, root_idx: int) -> dict:
    depths = {root_idx: 0}
    q = deque([root_idx])
    visited = np.zeros(arrs["n"], dtype=bool)
    visited[root_idx] = True
    while q:
        u = q.popleft()
        d = depths[u]
        for e_idx in arrs["out_index"][u]:
            v = int(arrs["dst"][e_idx])
            if not visited[v]:
                visited[v] = True
                depths[v] = d + 1
                q.append(v)
    return depths


def eccentricity(arrs: dict, start: int) -> int:
    """Max BFS depth from `start` along out-edges (the original _compute_depths)."""
    return max(compute_depths(arrs, start).values())


def depth_reinforcement(arrs: dict, depths: dict) -> float:
    if not depths:
        return 0.0
    src = arrs["src"]
    w = np.abs(arrs["w"])
    src_depths = np.full_like(src, -1, dtype=np.int64)
    for node_idx, d in depths.items():
        pos = np.where(src == node_idx)[0]
        if pos.size:
            src_depths[pos] = d
    mask = src_depths >= 1
    if np.sum(mask) < 2:
        return 0.0
    depths_used = src_depths[mask]
    weights_used = w[mask]
    max_d = int(depths_used.max())
    sum_by_depth = np.bincount(depths_used, weights=weights_used, minlength=max_d + 1)
    count_by_depth = np.bincount(depths_used, minlength=max_d + 1)
    valid = count_by_depth > 0
    means = sum_by_depth[valid] / count_by_depth[valid]
    depth_idxs = np.arange(len(valid))[valid]
    if len(means) < 2:
        return 0.0
    if np.allclose(means, means[0]):
        return 0.5
    corr = np.corrcoef(depth_idxs, means)[0, 1]
    if np.isnan(corr):
        return 0.0
    return float(max(0.0, corr))


def branch_propagation(arrs: dict, root_idx: int) -> float:
    n, src, dst, w, out_index = arrs["n"], arrs["src"], arrs["dst"], arrs["w"], arrs["out_index"]
    succ = out_index[root_idx]
    if succ.size == 0:
        return 0.0
    children = dst[succ]
    agreements = []
    for child_idx in np.unique(children):
        mask_root_child = (src == root_idx) & (dst == child_idx)
        if not np.any(mask_root_child):
            continue
        root_child_weight = float(w[mask_root_child][0])
        visited = np.zeros(n, dtype=bool)
        queue = deque([int(child_idx)])
        visited[int(child_idx)] = True
        subtree = []
        while queue:
            u = queue.popleft()
            subtree.append(u)
            for e_idx in out_index[u]:
                v = int(dst[e_idx])
                if not visited[v]:
                    visited[v] = True
                    queue.append(v)
        if not subtree:
            continue
        subtree = np.array(subtree, dtype=np.int64)
        src_in = np.isin(src, subtree)
        dst_in = np.isin(dst, subtree)
        mask_branch = (src_in | (src == child_idx)) & dst_in
        if not np.any(mask_branch):
            continue
        branch_avg = float(np.mean(w[mask_branch]))
        agreements.append(max(0.0, 1 - abs(root_child_weight - branch_avg) / 2.0))
    return float(np.mean(agreements)) if agreements else 0.0


def entropy(w32: np.ndarray) -> float:
    if len(w32) == 0:
        return 0
    bins = np.array([np.sum(w32 < -0.5), np.sum((w32 >= -0.5) & (w32 <= 0.5)), np.sum(w32 > 0.5)])
    total = bins.sum()
    if total == 0:
        return 0
    probs = bins / total
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log2(probs)))
