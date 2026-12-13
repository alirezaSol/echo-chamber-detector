"""
Check that the fast engine reproduces the original echo-chamber output.

    python3 tools/verify_legacy.py edges.csv original_nodes.json original_metrics.json

Runs the new engine in legacy mode and compares:
  * the nodes file byte for byte;
  * the metrics file field by field (every cluster, every metric). `diameter` is compared
    only for clusters of up to 100 nodes: above that the original picks 100 random nodes,
    so its own value changes between runs; there we check ours is never smaller.
  * the metrics file byte for byte after taking diameter out of the comparison.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from echo_engine.processor import EchoChamberProcessor  # noqa: E402


def main(csv, orig_nodes, orig_metrics):
    out = tempfile.mkdtemp()
    t = time.time()
    res = EchoChamberProcessor("id:replied_to_id").process(csv, out, mode="legacy")
    print(f"new engine: {time.time() - t:.2f}s  {res['statistics']}  {res['details']}")
    same_nodes = open(res["nodes_data_json_path"], "rb").read() == open(orig_nodes, "rb").read()
    print("nodes file byte-identical:", same_nodes)
    a = json.load(open(res["metrics_json_path"]))
    b = json.load(open(orig_metrics))
    print("same cluster ids in the same order:", list(a) == list(b))
    diffs, dia_checked, dia_big_ok, dia_big = 0, 0, 0, 0
    for cid, mb in b.items():
        ma = a.get(cid)
        for key, vb in mb.items():
            va = ma.get(key) if ma else None
            if key == "diameter":
                if mb["node_count"] <= 100:
                    dia_checked += 1
                    if va != vb:
                        diffs += 1
                        print("  diameter differs", cid, va, vb)
                else:
                    dia_big += 1
                    dia_big_ok += va >= vb
                continue
            if va != vb or type(va) is not type(vb) or (isinstance(vb, float) and str(va) != str(vb)):
                diffs += 1
                if diffs <= 10:
                    print("  differs", cid, key, va, vb)
    print(f"metric fields that differ: {diffs}  (diameter exact on {dia_checked} small clusters; "
          f"large clusters ours >= original: {dia_big_ok}/{dia_big})")
    strip = lambda d: json.dumps({c: {k: v for k, v in m.items() if k != "diameter"} for c, m in d.items()}, indent=2)
    print("metrics file byte-identical apart from large-cluster diameter:", strip(a) == strip(b),
          "| raw text identical:", open(res["metrics_json_path"], "rb").read() == open(orig_metrics, "rb").read())


if __name__ == "__main__":
    main(*sys.argv[1:4])
