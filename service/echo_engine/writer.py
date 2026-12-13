"""
Writes the two output files byte-for-byte in the format the original produced with
json.dump(..., indent=2):

  <name>_nodes.json    [ {"id", "partition", "is_echo_chamber", "color"}, ... ]  (nodes in
                       sorted-name order)
  <name>_metrics.json  { "<cluster id>": {16 metrics}, ... }  analyzed clusters first,
                       then the "skipped" small clusters, each group in cluster order

Lines are built with vectorized Polars string operations and streamed to disk in chunks,
so writing never holds the whole file in memory. Numbers are formatted like Python's
json (verified identical); ids are escaped like json.dumps (ensure_ascii).
"""

from __future__ import annotations

import json

import numpy as np
import polars as pl

from echo_engine.legacy_metrics import METRIC_ORDER

CHUNK = 1_000_000
ECHO_COLOR, OTHER_COLOR = "#FF0000", "#0000FF"
_PLAIN_ID = r'^[\x20\x21\x23-\x5b\x5d-\x7e]*$'          # printable ASCII except " and \


def _json_strings(s: pl.Series) -> pl.Series:
    plain = s.str.contains(_PLAIN_ID)
    out = '"' + s + '"'
    if not plain.all():
        idx = np.flatnonzero(~plain.to_numpy())
        out = out.scatter(idx, [json.dumps(v) for v in s.gather(idx).to_list()])
    return out


class _JsonLinesWriter:
    """Streams entries of a JSON array/object (one pre-formatted entry per element of a
    string Series) to disk: `open_b` + entries joined by ",\n" + "\n" + `close_b`, or just
    `empty` when nothing was added -- the bytes json.dump(..., indent=2) writes. Entries
    can be added in any number of batches; Polars writes them straight from Rust."""
    def __init__(self, path: str, open_b: bytes, close_b: bytes, empty: bytes):
        self.f = open(path, "wb")
        self.close_b, self.empty = close_b, empty
        self.count = 0
        self.f.write(open_b)

    def add(self, lines: pl.Series) -> None:
        for a in range(0, lines.len(), CHUNK):
            part = lines[a:a + CHUNK]
            pl.DataFrame({"x": part + ","}).write_csv(self.f, include_header=False, quote_style="never")
            self.count += part.len()

    def close(self) -> int:
        if self.count == 0:
            self.f.seek(0)
            self.f.truncate()
            self.f.write(self.empty)
        else:                                   # drop the last entry's "," -> "...}\n" + close
            self.f.seek(-2, 2)
            self.f.truncate()
            self.f.write(b"\n" + self.close_b)
        self.f.close()
        return self.count


class NodesWriter(_JsonLinesWriter):
    def __init__(self, path: str):
        super().__init__(path, b"[\n", b"]", b"[]")

    def add_nodes(self, names: pl.Series, label: np.ndarray, echo_by_cluster: np.ndarray) -> None:
        """Nodes in sorted-name order; label = their cluster ids."""
        for a in range(0, names.len(), CHUNK):
            b = min(names.len(), a + CHUNK)
            lab = np.asarray(label[a:b])
            echo = echo_by_cluster[lab]
            df = pl.DataFrame({"id": _json_strings(names[a:b]), "p": lab,
                               "e": np.where(echo, "true", "false"),
                               "c": np.where(echo, ECHO_COLOR, OTHER_COLOR)})
            self.add(df.select(pl.format('  {{\n    "id": {},\n    "partition": {},\n    "is_echo_chamber": {},\n'
                                         '    "color": "{}"\n  }}', "id", "p", "e", "c").alias("x"))["x"])


class MetricsWriter(_JsonLinesWriter):
    """Analyzed clusters first (add_analyzed, in cluster order, any number of batches),
    then the skipped small clusters (add_skipped)."""
    def __init__(self, path: str):
        super().__init__(path, b"{\n", b"}", b"{}")

    def add_analyzed(self, table: pl.DataFrame) -> None:
        floats = [c for c in METRIC_ORDER if table.schema[c] == pl.Float64]
        analyzed = table.filter(pl.col("analyzed")).with_columns(
            [pl.col(c).cast(pl.Utf8) for c in floats]
            + [pl.col("is_echo_chamber").replace_strict({True: "true", False: "false"}, return_dtype=pl.Utf8)])
        lines = ['    "{}": {{}}'.format(c) for c in METRIC_ORDER]
        tmpl = '  "{}": {{\n' + ",\n".join(lines) + "\n  }}"
        self.add(analyzed.select(pl.format(tmpl, "cluster", *METRIC_ORDER).alias("x"))["x"])

    def add_skipped(self, cluster: np.ndarray, node_count: np.ndarray) -> None:
        df = pl.DataFrame({"cluster": cluster, "node_count": node_count})
        self.add(df.select(pl.format('  "{}": {{\n    "node_count": {},\n    "is_echo_chamber": false,\n'
                                     '    "skipped": true\n  }}', "cluster", "node_count").alias("x"))["x"])


def write_nodes(path: str, names: pl.Series, label: np.ndarray, echo_by_cluster: np.ndarray) -> int:
    w = NodesWriter(path)
    w.add_nodes(names, label, echo_by_cluster)
    return w.close()


def write_metrics(path: str, table: pl.DataFrame) -> int:
    w = MetricsWriter(path)
    w.add_analyzed(table)
    skipped = table.filter(~pl.col("analyzed"))
    w.add_skipped(skipped["cluster"].to_numpy(), skipped["node_count"].to_numpy())
    return w.close()
