"""
EchoChamberProcessor: CSV in, the original two JSON files out.

    proc = EchoChamberProcessor("id:replied_to_id")
    summary = proc.process("edges.csv", out_dir="results", mode="legacy")

Modes:
  legacy  the original numbers and verdicts, byte for byte -- including the original's
          nodes-file bug (every node is written with is_echo_chamber false / blue because
          the cluster lookup used an int key on a dict with string keys);
  v2      the same files and fields, with the root-based metrics, the trained verdict and
          the nodes file coloured correctly (see echo_engine/v2.py).
"""

from __future__ import annotations

import os
import re
import time

import numpy as np
import polars as pl

from echo_engine import graph_core as gc
from echo_engine.chunked import budget_bytes, estimate_in_memory_bytes, process_chunked
from echo_engine.groups import process_groups
from echo_engine.legacy_metrics import compute_legacy_metrics
from echo_engine.lexicon import edge_weights, fill_node_neg
from echo_engine.chat_export import flat_columns, is_telegram_export
from echo_engine.v2 import compute_v2_metrics, model_path_for
from echo_engine.report import ReportsWriter, thread_reports
from echo_engine.writer import write_metrics, write_nodes


def text_weights(n, names, src, dst, edges: pl.DataFrame, roots: pl.DataFrame) -> np.ndarray:
    """Keyword-list weight of every reply edge (echo_engine/lexicon.py); the parent's
    negation count comes from the parent's own row (a reply row, or a root row)."""
    node_neg = np.full(n, -1, np.int32)
    neg = edges["neg_n"].to_numpy().astype(np.int32)
    fill_node_neg(src, neg, node_neg)
    if roots.height:
        hit = roots.join(pl.DataFrame({"src": names, "i": np.arange(n)}), on="src", how="inner",
                         maintain_order="left").unique("i", keep="first", maintain_order=True)
        i, g = hit["i"].to_numpy(), hit["neg_n"].to_numpy().astype(np.int32)
        unset = node_neg[i] < 0
        node_neg[i[unset]] = g[unset]
    w = np.empty(src.size)
    edge_weights(edges["agree_n"].to_numpy(), edges["disagree_n"].to_numpy(), neg, src, dst, node_neg, w)
    return w


class EchoChamberProcessor:
    def __init__(self, antology_str: str, on_step=None):
        self.antology_str = antology_str
        self.timings: dict[str, float] = {}
        self.kind = "weight"
        self.on_step = on_step          # optional callback(progress 0..1, message)

    def antology_name(self) -> str:
        """Same file-name slug as the original _get_antology_name."""
        clean = re.sub(r'[^a-zA-Z0-9_]', '_', self.antology_str)
        clean = re.sub(r'_+', '_', clean)
        return clean[:50].strip('_') if len(clean) > 50 else clean.strip('_')

    STEPS = {"read_csv": (0.25, "Reading the CSV"), "number_nodes": (0.4, "Numbering the messages"),
             "clusters": (0.5, "Finding the threads"), "tree_structure": (0.55, "Reading thread shapes"),
             "metrics": (0.7, "Measuring every thread"), "write_json": (1.0, "Writing the two JSON files")}

    def _tick(self, name: str, t0: float) -> float:
        now = time.time()
        self.timings[name] = round(now - t0, 3)
        if self.on_step:
            frac, _ = self.STEPS[name]
            nxt = list(self.STEPS)[min(list(self.STEPS).index(name) + 1, len(self.STEPS) - 1)]
            self.on_step(frac, self.STEPS[nxt][1] + "…" if frac < 1 else "Done")
        return now

    def thread_table(self, csv_path: str):
        """For training/benchmarking: (node names, v2 thread features, legacy table)."""
        from echo_engine.v2 import thread_features
        self.kind = gc.input_kind(csv_path)
        names, src, dst, w, _ = self._load(csv_path, time.time())
        n = names.len()
        label, k = gc.weak_components(n, src, dst)
        parent, irregular, depth = gc.tree_structure(n, src, dst)
        t, root = thread_features(n, src, dst, w, label, k, parent, irregular, depth)
        legacy = compute_legacy_metrics(n, src, dst, w, label, k, parent, irregular, depth)
        return names, t.with_columns(pl.Series("root_id", names.gather(root))), legacy.table

    GROUP_STEPS = {"read_csv": (0.6, "Reading the exports"), "number_nodes": (0.62, "Planning the groups"),
                   "metrics": (0.97, "Measuring every group"), "write_json": (1.0, "Writing the JSON files")}

    def process(self, csv_path: str, out_dir: str, mode: str = "legacy", engine: str = "auto",
                time_unit: str | None = None) -> dict:
        """engine: "memory" (fastest, needs RAM ~ 5x the CSV size), "chunked" (bounded RAM,
        set by ECHO_MEMORY_GB, default 6), or "auto" (memory when it fits the budget).
        Both give the same files, byte for byte.

        Chat groups (a Telegram JSON export: file, folder or .zip; or a flat table with a
        group column) are analysed per whole group instead (echo_engine/groups.py). With
        `time_unit` ("auto", "minute", "hour" or "day") they also get
        <anthology>_timeline.json: each group's agreement polarity per time slot
        (echo_engine/timeline.py). Reply threads have no time, so no timeline."""
        if not os.path.exists(csv_path):
            raise ValueError("Data source not accessible")
        if mode not in ("legacy", "v2"):
            raise ValueError(f"unknown mode {mode!r} (use 'legacy' or 'v2')")
        os.makedirs(out_dir, exist_ok=True)
        name = self.antology_name()
        metrics_path = os.path.join(out_dir, f"{name}_metrics.json")
        nodes_path = os.path.join(out_dir, f"{name}_nodes.json")
        reports_path = os.path.join(out_dir, f"{name}_reports.json") if mode == "v2" else None
        if reports_path is None and os.path.exists(os.path.join(out_dir, f"{name}_reports.json")):
            os.remove(os.path.join(out_dir, f"{name}_reports.json"))      # no stale reports next to legacy output
        flat = None if is_telegram_export(csv_path) else flat_columns(csv_path)
        if is_telegram_export(csv_path) or flat is not None:
            return self._process_groups(csv_path, out_dir, name, metrics_path, nodes_path, flat, reports_path,
                                        time_unit)
        self.kind = gc.input_kind(csv_path)
        if engine == "auto":
            engine = "memory" if estimate_in_memory_bytes(csv_path) <= budget_bytes() else "chunked"
        if engine == "chunked":
            (gc.scan_text_messages if self.kind == "text" else gc.scan_edges)(csv_path).collect_schema()
            start = time.time()
            clock = {"t": start}

            def tick(step):
                clock["t"] = self._tick(step, clock["t"])
            r = process_chunked(csv_path, metrics_path, nodes_path, mode, tick, kind=self.kind, reports_path=reports_path)
            n, E, k, info = r["n"], r["E"], r["k"], r["info"]
            echo_clusters = info.pop("echo_clusters")
        elif engine == "memory":
            start = time.time()
            n, E, k, info, echo_clusters = self._process_memory(csv_path, metrics_path, nodes_path, mode, start,
                                                                reports_path)
        else:
            raise ValueError(f"unknown engine {engine!r} (use 'auto', 'memory' or 'chunked')")
        return {
            "nodes_data_json_path": nodes_path, "metrics_json_path": metrics_path, "reports_json_path": reports_path,
            "statistics": {"nodes_processed": int(n), "edges_processed": int(E),
                           "clusters_found": int(k), "processing_time_seconds": round(time.time() - start, 3)},
            "details": {**info, "mode": mode, "engine": engine,
                        "agreement": "persian keyword list" if self.kind == "text" else "weight column", "echo_clusters": int(echo_clusters),
                        "timings": self.timings},
        }

    def _process_groups(self, path, out_dir, name, metrics_path, nodes_path, flat, reports_path=None,
                        time_unit=None) -> dict:
        self.kind = "groups"
        self.STEPS = self.GROUP_STEPS
        groups_path = os.path.join(out_dir, f"{name}_groups.json")
        start = time.time()
        clock = {"t": start}

        def tick(step):
            clock["t"] = self._tick(step, clock["t"])
        r = process_groups(path, metrics_path, nodes_path, groups_path, tick, budget_bytes(),
                           tmp_root=os.environ.get("ECHO_TMP_DIR") or out_dir, flat_cols=flat,
                           reports_path=reports_path or os.path.join(out_dir, f"{name}_reports.json"),
                           timeline_path=os.path.join(out_dir, f"{name}_timeline.json") if time_unit else None,
                           timeline_unit=time_unit or "auto")
        info = r["info"]
        return {
            "nodes_data_json_path": nodes_path, "metrics_json_path": metrics_path, "groups_json_path": groups_path,
            "reports_json_path": reports_path or os.path.join(out_dir, f"{name}_reports.json"),
            "timeline_json_path": info.get("timeline_path"),
            "statistics": {"nodes_processed": int(r["n"]), "edges_processed": int(r["E"]),
                           "clusters_found": int(r["k"]), "processing_time_seconds": round(time.time() - start, 3)},
            "details": {**{k: v for k, v in info.items() if k not in ("echo_clusters", "groups_path", "timeline_path")},
                        "mode": "groups", "engine": "groups", "unit": "one cluster per chat group",
                        "input": "telegram json export" if flat is None else "flat table",
                        "agreement": "persian keyword list", "echo_clusters": int(info["echo_clusters"]),
                        "timings": self.timings},
        }

    def _load(self, csv_path, t):
        """-> sorted node names, src/dst indices, weights (given, or from the keyword list)."""
        if self.kind == "text":
            msgs = gc.scan_text_messages(csv_path).collect(engine="streaming")
            edges = msgs.filter(pl.col("dst").is_not_null())
            roots = msgs.filter(pl.col("dst").is_null()).select("src", "neg_n")
            del msgs
        else:
            edges = gc.read_edges(csv_path)
        t = self._tick("read_csv", t)
        names, src, dst = gc.encode_nodes(edges)
        if self.kind == "text":
            w = text_weights(names.len(), names, src, dst, edges, roots)
        else:
            w = edges["w"].to_numpy()
        return names, src, dst, w, self._tick("number_nodes", t)

    def _process_memory(self, csv_path, metrics_path, nodes_path, mode, start, reports_path=None):
        t = start
        names, src, dst, w, t = self._load(csv_path, t)
        n = names.len()
        label, k = gc.weak_components(n, src, dst)
        t = self._tick("clusters", t)
        parent, irregular, depth = gc.tree_structure(n, src, dst)
        t = self._tick("tree_structure", t)
        if mode == "legacy":
            res = compute_legacy_metrics(n, src, dst, w, label, k, parent, irregular, depth)
            table, echo, info = res.table, res.echo, {**res.stats, "method": "legacy rule"}
        else:
            table, echo, info, feats = compute_v2_metrics(n, src, dst, w, label, k, parent, irregular, depth,
                                                      model_path=model_path_for(self.kind))
        del parent, irregular, depth, w, dst
        t = self._tick("metrics", t)
        write_metrics(metrics_path, table)
        if mode == "v2" and reports_path:
            rw = ReportsWriter(reports_path)
            rw.add_reports(thread_reports(table, feats))
            rw.close()
        node_echo = np.zeros(k, dtype=bool) if mode == "legacy" else echo
        write_nodes(nodes_path, names, label, node_echo)
        self._tick("write_json", t)
        return n, src.size, k, info, int(echo.sum())
