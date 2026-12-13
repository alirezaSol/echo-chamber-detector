"""
Echo Lab -- a local, stand-alone playground for the echo-chamber service.

Runs on 127.0.0.1 only. It READS the echo_chamber_service project (its fake-data
generators, detection engine, keyword list and trained models) but never writes into it:
generated data, results, Numba's compile cache and Python's bytecode cache all live inside
this echo_lab folder.

    ./start.sh                   # then open http://127.0.0.1:8780

Set ECHO_SERVICE to point at a different copy of the service folder.
"""

from __future__ import annotations

import json
import os
import secrets
import shutil
import sys
import threading
import time
import traceback
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True                    # never write .pyc files into the service folder
SERVICE = Path(os.environ.get("ECHO_SERVICE", HERE / "service")).resolve()
DATA = HERE / "data"
WORK = HERE / "work"
DATA.mkdir(exist_ok=True)
WORK.mkdir(exist_ok=True)
os.environ.setdefault("NUMBA_CACHE_DIR", str(WORK / "numba_cache"))   # compiled kernels stay here
os.environ.setdefault("ECHO_TMP_DIR", str(WORK))
os.chdir(WORK)

if not (SERVICE / "echo_engine").is_dir():
    sys.exit(f"echo_chamber_service not found at {SERVICE} -- set ECHO_SERVICE to its folder")
sys.path.insert(0, str(SERVICE))
sys.path.insert(0, str(SERVICE / "tools"))

import numpy as np                                                  # noqa: E402
import polars as pl                                                 # noqa: E402
import uvicorn                                                      # noqa: E402
from fastapi import FastAPI, HTTPException                          # noqa: E402
from fastapi.responses import FileResponse                          # noqa: E402
from fastapi.staticfiles import StaticFiles                         # noqa: E402
from pydantic import BaseModel, Field                               # noqa: E402

import generate_group_data as GG                                    # noqa: E402
import generate_test_data as GT                                     # noqa: E402
from echo_engine import groups as EG                                # noqa: E402
from echo_engine import writer as EW                                # noqa: E402
from echo_engine.lexicon import AGREE_NO_CUE, NEGATED_REPLY, cue_counts   # noqa: E402
from echo_engine.processor import EchoChamberProcessor              # noqa: E402
from echo_engine import timeline as TL                              # noqa: E402

MAX_DRAWN = 2500          # clusters drawn on the map (threads: biggest + a random sample)
MAX_TREES = 400           # threads whose reply tree is prepared for drawing
TREE_MAX_SIZE = 150       # ...when they have at most this many messages
TIMELINE_BINS = 48        # groups: time bins of the agreement timeline

app = FastAPI(title="Echo Lab", docs_url=None, redoc_url=None)


@app.middleware("http")
async def _fresh_pages(request, call_next):
    """The page's own files are always re-checked, so an updated page shows at once."""
    resp = await call_next(request)
    if not request.url.path.startswith("/api/"):
        resp.headers["Cache-Control"] = "no-cache"
    return resp


JOBS: dict[str, dict] = {}
RUN_LOCK = threading.Lock()


# ---------------------------------------------------------------- jobs
def _new_job(kind: str, dataset: str) -> dict:
    job = {"id": uuid.uuid4().hex[:12], "kind": kind, "dataset": dataset, "status": "queued",
           "progress": 0.0, "message": "Waiting…", "log": [], "error": None, "started": time.time()}
    JOBS[job["id"]] = job
    return job


def _run(job: dict, fn) -> None:
    def target():
        with RUN_LOCK:
            job["status"] = "running"
            try:
                fn(job)
                job.update(status="done", progress=1.0)
            except Exception as e:
                job.update(status="error", error=f"{type(e).__name__}: {e}")
                traceback.print_exc()
    threading.Thread(target=target, daemon=True).start()


def _step(job: dict, progress: float, message: str, log: bool = False) -> None:
    job["progress"] = round(float(progress), 4)
    job["message"] = message
    if log:
        job["log"].append(message)


# ---------------------------------------------------------------- generate
class GenerateRequest(BaseModel):
    kind: str = Field("threads", description="threads (tweet-like reply threads) or groups (Telegram exports)")
    total_messages: int = Field(1_000_000, ge=1_000)
    echo_rate: float | None = Field(None, ge=0, le=1, description="blank = random 0.3-0.6")
    id_style: str = "tweet"
    max_group: int = Field(2_000_000, ge=200)
    seed: int | None = None


def _generate(job: dict, req: GenerateRequest, folder: Path) -> None:
    seed = req.seed if req.seed is not None else secrets.randbelow(2**31)
    t0 = time.time()

    def progress(done, total):
        _step(job, 0.02 + 0.96 * done / max(total, 1), f"{done:,} of {total:,} messages written…")
    _step(job, 0.01, "Planning the data…")
    if req.kind == "threads":
        info = GT.generate(str(folder / "messages.csv"), req.total_messages, None, req.echo_rate, req.id_style,
                           seed, 500_000, progress, "text")
        (folder / "messages.labels.csv").rename(folder / "labels.csv")
        units, echo_units = info["threads_5plus"], info["echo_threads"]
        unit = "threads"
    else:
        info = GG.generate(str(folder / "exports"), req.total_messages, seed, req.max_group, req.echo_rate, progress)
        Path(info["labels"]).rename(folder / "labels.csv")
        units, echo_units = info["analyzable_groups"], info["echo_groups"]
        unit = "groups"
    size = sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())
    meta = {"dataset": folder.name, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "kind": req.kind, "seed": seed,
            "messages": info["messages"], "units": units, "unit": unit, "echo_units": echo_units,
            "id_style": info.get("id_style"), "files": info.get("files"), "disk_mb": round(size / 1e6, 1),
            "seconds": round(time.time() - t0, 1)}
    (folder / "meta.json").write_text(json.dumps(meta, indent=2))
    job["result"] = meta
    what = "threads with 5+ messages" if unit == "threads" else "groups big enough to judge"
    _step(job, 1.0, f"Done: {info['messages']:,} messages, {units:,} {what}, {echo_units:,} of them echo chambers "
                    f"({meta['seconds']}s)", log=True)


@app.post("/api/generate")
def generate(req: GenerateRequest):
    if req.kind not in ("threads", "groups"):
        raise HTTPException(400, "kind must be threads or groups")
    if req.id_style not in GT.ID_STYLES:
        raise HTTPException(400, f"id_style must be one of {GT.ID_STYLES}")
    folder = DATA / f"{time.strftime('data_%Y%m%d_%H%M%S')}_{secrets.token_hex(2)}"
    folder.mkdir(parents=True)
    job = _new_job("generate", folder.name)
    _run(job, lambda j: _generate(j, req, folder))
    return {"job": job["id"], "dataset": folder.name}


# ---------------------------------------------------------------- detect (with a tap on the writers)
class _Tap:
    """While a detection runs, copies what the service writes (metrics per cluster, the
    partition of chosen messages, group timelines) -- the service's files stay the same."""
    def __init__(self, roots: pl.DataFrame | None):
        self.analyzed: list[pl.DataFrame] = []
        self.skipped: list[pl.DataFrame] = []
        self.roots = roots                      # threads: (root, ...) of labelled threads
        self.root_part: list[pl.DataFrame] = []
        self.sample: np.ndarray | None = None   # clusters whose members we keep (tree drawings)
        self.members: list[pl.DataFrame] = []
        self.timelines: dict[int, dict] = {}
        self.pulse: list[pl.DataFrame] = []     # groups: (cluster, ts, w) of every message, for the pulse chart
        self.pulse_feats: list[pl.DataFrame] = []   # groups: cluster, messages, members and G_FEATURES


TAP: _Tap | None = None
_orig = {"analyzed": EW.MetricsWriter.add_analyzed, "skipped": EW.MetricsWriter.add_skipped,
         "nodes": EW.NodesWriter.add_nodes, "features": EG.group_features}


def _tap_analyzed(self, table):
    if TAP is not None:
        TAP.analyzed.append(table.filter(pl.col("analyzed")).drop("analyzed"))
    return _orig["analyzed"](self, table)


def _tap_skipped(self, cluster, node_count):
    if TAP is not None:
        TAP.skipped.append(pl.DataFrame({"cluster": np.asarray(cluster), "node_count": np.asarray(node_count)}))
    return _orig["skipped"](self, cluster, node_count)


def _choose_sample(tap: _Tap) -> None:
    a = pl.concat(tap.analyzed) if tap.analyzed else pl.DataFrame({"cluster": [], "node_count": []})
    small = a.filter(pl.col("node_count").is_between(5, TREE_MAX_SIZE))
    if small.height > MAX_TREES:
        small = small.sample(MAX_TREES, seed=7)
    tap.sample = np.sort(small["cluster"].to_numpy())


def _tap_nodes(self, names, label, echo_by_cluster):
    if TAP is not None and TAP.roots is not None:
        lab = np.asarray(label)
        TAP.root_part.append(pl.DataFrame({"root": names, "cluster": lab}).join(TAP.roots, on="root"))
        if TAP.sample is None:
            _choose_sample(TAP)
        keep = np.isin(lab, TAP.sample)
        if keep.any():
            TAP.members.append(pl.DataFrame({"id": names.filter(pl.Series(keep)), "cluster": lab[keep]}))
    return _orig["nodes"](self, names, label, echo_by_cluster)


def _tap_features(df):
    out = _orig["features"](df)
    if TAP is not None:
        prepared, off = out[0], out[1]
        if "w" in prepared.columns:
            TAP.pulse.append(prepared.select("cluster", "ts", pl.col("w").cast(pl.Float32)))
            TAP.pulse_feats.append(out[4].with_columns(pl.Series("cluster", out[2]), pl.Series("messages", np.diff(off)),
                                                       pl.Series("members", out[3])))
        cue = (pl.when(pl.col("agree_n") > pl.col("disagree_n")).then(1)
               .when(pl.col("disagree_n") > pl.col("agree_n")).then(-1).otherwise(0))
        t = (prepared.select("cluster", "ts", cue.alias("cue"))
             .with_columns(((pl.col("ts") - pl.col("ts").min().over("cluster"))
                            / (pl.col("ts").max().over("cluster") - pl.col("ts").min().over("cluster")).clip(1)
                            * (TIMELINE_BINS - 1)).floor().cast(pl.Int32).alias("bin"))
             .group_by("cluster", "bin").agg(pl.len().alias("n"), (pl.col("cue") == 1).sum().alias("a"),
                                             (pl.col("cue") == -1).sum().alias("d")).sort("cluster", "bin"))
        span = prepared.group_by("cluster").agg(pl.col("ts").min().alias("t0"), pl.col("ts").max().alias("t1"))
        for (c,), part in t.partition_by("cluster", as_dict=True).items():
            TAP.timelines[int(c)] = {"bin": part["bin"].to_list(), "n": part["n"].to_list(),
                                     "a": part["a"].to_list(), "d": part["d"].to_list()}
        for r in span.iter_rows():
            TAP.timelines.setdefault(int(r[0]), {}).update(t0=int(r[1]), t1=int(r[2]))
    return out


EW.MetricsWriter.add_analyzed = _tap_analyzed
EW.MetricsWriter.add_skipped = _tap_skipped
EW.NodesWriter.add_nodes = _tap_nodes
EG.group_features = _tap_features


def _reports(out: Path, clusters: list[int]) -> dict[int, str]:
    """The Persian paragraphs of the given clusters, read line by line from the reports file."""
    files = list(out.glob("*_reports.json"))
    if not files or not clusters:
        return {}
    lines = (pl.scan_csv(files[0], has_header=False, separator="\x1f", quote_char=None, new_columns=["l"],
                         schema_overrides={"l": pl.Utf8})
             .select(pl.col("l").str.extract_groups(r'^  "(\d+)": "(.*)",?$').alias("g"))
             .select(pl.col("g").struct.field("1").cast(pl.Int64, strict=False).alias("c"),
                     pl.col("g").struct.field("2").alias("r"))
             .filter(pl.col("c").is_in(clusters)).collect(engine="streaming"))
    return dict(zip(lines["c"].to_list(), lines["r"].to_list()))


def _thread_trees(csv_path: Path, members: pl.DataFrame) -> dict:
    """Reply trees of the sampled threads: each message with its parent, text and the
    keyword-list agreement with its parent (the service's rule)."""
    if members.height == 0:
        return {}
    names = pl.scan_csv(csv_path, n_rows=0, infer_schema=False).collect_schema().names()
    src = "source" if "source" in names else "id"
    dst = "destination" if "destination" in names else "replied_to_id"
    txt = "text" if "text" in names else ("message" if "message" in names else None)
    if txt is None:
        return {}
    ids = members["id"]
    rows = (pl.scan_csv(csv_path, infer_schema=False).select(pl.col(src).alias("id"), pl.col(dst).alias("parent"),
                                                              pl.col(txt).alias("text"))
            .filter(pl.col("id").is_in(ids.implode())).collect(engine="streaming")
            .unique("id", keep="first").join(members, on="id"))
    rows = rows.with_columns(cue_counts(pl.col("text")))
    neg = rows.select(pl.col("id").alias("parent"), pl.col("neg_n").alias("pneg"))
    rows = rows.join(neg, on="parent", how="left").with_columns(
        pl.when(pl.col("parent").is_null() | (pl.col("parent") == "")).then(None)
        .when((pl.col("agree_n") + pl.col("disagree_n")) > 0)
        .then((pl.col("agree_n").cast(pl.Float64) - pl.col("disagree_n")) / (pl.col("agree_n") + pl.col("disagree_n") + 0.5))
        .when(pl.col("neg_n") > pl.col("pneg").fill_null(0)).then(NEGATED_REPLY).otherwise(AGREE_NO_CUE)
        .round(2).alias("w"))
    out = {}
    for (c,), part in rows.partition_by("cluster", as_dict=True).items():
        out[str(c)] = part.select("id", "parent", "text", "w").to_dicts()
    return out


def _detect(job: dict, folder: Path, unit: str = "auto") -> None:
    global TAP
    meta = json.loads((folder / "meta.json").read_text())
    kind = meta["kind"]
    src = folder / ("messages.csv" if kind == "threads" else "exports")
    if kind == "groups" and not src.exists():           # or one file of messages (CSV / JSON / NDJSON / Parquet)
        src = next((folder / f"messages.{e}" for e in ("csv", "json", "ndjson", "jsonl", "parquet")
                    if (folder / f"messages.{e}").exists()), src)
    out = folder / "out"
    shutil.rmtree(out, ignore_errors=True)
    labels = pl.read_csv(folder / "labels.csv", schema_overrides={"root": pl.Utf8, "group_id": pl.Utf8}) \
        if (folder / "labels.csv").exists() else None
    roots = None
    if kind == "threads" and labels is not None:
        roots = labels.filter(pl.col("size") >= 5).select("root")
    t0 = time.time()

    def on_step(p, m):
        _step(job, 0.02 + 0.86 * p, m)
    TAP = _Tap(roots)
    try:
        res = EchoChamberProcessor("echo_lab", on_step=on_step).process(str(src), str(out), mode="v2",
                                                                        time_unit=unit if kind == "groups" else None)
        tap = TAP
    finally:
        TAP = None
    _step(job, 0.9, "Preparing the map…")
    metrics = pl.concat(tap.analyzed) if tap.analyzed else pl.DataFrame()
    skipped = pl.concat(tap.skipped) if tap.skipped else pl.DataFrame({"cluster": [], "node_count": []})
    cols = ["cluster", "node_count", "edge_count", "diameter", "centrality", "AAR", "RAB", "EI", "entropy",
            "homophily_index", "depth_reinforcement", "branch_propagation", "tree_polarization",
            "echo_chamber_score", "is_echo_chamber"]
    metrics = metrics.select(cols) if metrics.height else pl.DataFrame(schema={c: pl.Float64 for c in cols})
    allc = pl.concat([metrics.with_columns(pl.lit(False).alias("skipped")),
                      skipped.with_columns(pl.lit(False).alias("is_echo_chamber"), pl.lit(True).alias("skipped"))],
                     how="diagonal_relaxed")
    # the generator's answers
    if kind == "threads" and labels is not None:
        rp = pl.concat(tap.root_part) if tap.root_part else pl.DataFrame({"root": [], "cluster": []})
        truth = rp.join(labels.select("root", "is_echo", "scenario"), on="root").unique("cluster", keep="first")
        allc = allc.join(truth.select("cluster", "is_echo", "scenario", "root"), on="cluster", how="left")
    elif kind == "groups":
        g = json.loads(next(out.glob("*_groups.json")).read_text())
        if tap.pulse:                       # every message's answer weight, to redraw the pulse in another unit
            pl.concat(tap.pulse).write_parquet(folder / "pulse_source.parquet", compression="zstd")
            pl.concat(tap.pulse_feats).write_parquet(folder / "pulse_features.parquet")
        gt = pl.DataFrame([(int(c), v["group_id"], v["name"], v["members"]) for c, v in g.items()],
                          schema=["cluster", "group_id", "name", "members"], orient="row")
        allc = allc.join(gt, on="cluster", how="left")
        if labels is not None:
            allc = allc.join(labels.select("group_id", "is_echo", "scenario"), on="group_id", how="left")
    # accuracy over every judged cluster with a known answer
    judged = allc.filter(~pl.col("skipped") & pl.col("is_echo").is_not_null() & (pl.col("node_count") >= 5)) \
        if "is_echo" in allc.columns else pl.DataFrame()
    summary = {}
    if judged.height:
        y, p = judged["is_echo"].to_numpy().astype(bool), judged["is_echo_chamber"].to_numpy().astype(bool)
        tp, fp, tn, fn = int((y & p).sum()), int((~y & p).sum()), int((~y & ~p).sum()), int((y & ~p).sum())
        by = (judged.with_columns((pl.col("is_echo") == pl.col("is_echo_chamber")).alias("ok"))
              .group_by("scenario").agg(pl.col("ok").mean().round(3), pl.len()).sort("scenario"))
        hist = []
        for lab_ in (True, False):
            sc = judged.filter(pl.col("is_echo") == lab_)["echo_chamber_score"].to_numpy()
            hist.append(np.histogram(sc, bins=20, range=(0, 1))[0].tolist())
        summary = {"judged": judged.height, "accuracy": round((tp + tn) / judged.height, 4),
                   "precision": round(tp / max(tp + fp, 1), 4), "recall": round(tp / max(tp + fn, 1), 4),
                   "tp": tp, "fp": fp, "tn": tn, "fn": fn, "by_scenario": by.to_dicts(),
                   "hist_echo": hist[0], "hist_other": hist[1]}
    # what to draw
    if allc.height > MAX_DRAWN:
        big = allc.sort("node_count", descending=True).head(MAX_DRAWN // 3)
        rest = allc.join(big.select("cluster"), on="cluster", how="anti").filter(pl.col("node_count") >= 5)
        if tap.sample is not None and tap.sample.size:
            rest_s = rest.filter(pl.col("cluster").is_in(tap.sample.tolist()))
            rest = pl.concat([rest_s, rest.join(rest_s.select("cluster"), on="cluster", how="anti")
                              .sample(max(0, min(rest.height - rest_s.height, MAX_DRAWN - big.height - rest_s.height)),
                                      seed=3)])
        drawn = pl.concat([big, rest.head(MAX_DRAWN - big.height)], how="diagonal_relaxed")
    else:
        drawn = allc
    drawn = drawn.sort("node_count", descending=True)
    trees = {}
    if kind == "threads" and tap.members:
        _step(job, 0.94, "Drawing sample threads: reading their messages…")
        trees = _thread_trees(src, pl.concat(tap.members))
    _step(job, 0.97, "Reading the Persian reports of the drawn clusters…")
    reports = _reports(out, drawn["cluster"].cast(pl.Int64).to_list())
    clusters = []
    for r in drawn.iter_rows(named=True):
        r = {k: (None if isinstance(v, float) and v != v else v) for k, v in r.items()}
        if kind == "groups":
            r["timeline"] = tap.timelines.get(int(r["cluster"]))
        r["has_tree"] = str(r["cluster"]) in trees
        r["report"] = reports.get(int(r["cluster"]))
        clusters.append(r)
    s = res["statistics"]
    stats = {"kind": kind, "messages": s["nodes_processed"], "links": s["edges_processed"],
             "clusters": s["clusters_found"], "echo": res["details"]["echo_clusters"],
             "skipped": skipped.height, "seconds": s["processing_time_seconds"],
             "timings": res["details"].get("timings", {}), "drawn": len(clusters), **summary}
    (folder / "map.json").write_text(json.dumps({"statistics": stats, "clusters": clusters}, ensure_ascii=False))
    (folder / "trees.json").write_text(json.dumps(trees, ensure_ascii=False))
    unit = "threads" if kind == "threads" else "groups"
    acc = f", {summary['accuracy']:.1%} right" if summary else ""
    _step(job, 1.0, f"Done in {s['processing_time_seconds']}s: {stats['clusters']:,} {unit}, "
                    f"{stats['echo']:,} echo chambers{acc}", log=True)
    job["result"] = stats


@app.post("/api/detect/{dataset}")
def detect(dataset: str, unit: str = "auto"):
    folder = _dataset(dataset)
    if not (folder / "meta.json").exists():
        raise HTTPException(400, "This dataset has no messages yet")
    if unit not in ("auto", *TL.UNITS):
        raise HTTPException(400, "unit must be auto, minute, hour or day")
    (folder / "pulse_source.parquet").unlink(missing_ok=True)
    (folder / "pulse_features.parquet").unlink(missing_ok=True)
    job = _new_job("detect", dataset)
    _run(job, lambda j: _detect(j, folder, unit))
    return {"job": job["id"]}


@app.get("/api/timeline/{dataset}/{cluster}")
def group_timeline(dataset: str, cluster: int, unit: str = ""):
    """One chat group's echo intensity over time: from the service's timeline file when it was made
    with this unit, otherwise computed now from the saved answer weights."""
    folder = _dataset(dataset)
    out = folder / "out"
    gfile = next(out.glob("*_groups.json"), None) if out.is_dir() else None
    if gfile is None:
        raise HTTPException(404, "Only chat groups have a timeline (reply threads have no time).")
    info = json.loads(gfile.read_text()).get(str(cluster))
    if info is None:
        raise HTTPException(404, "No such group")
    gid = str(info["group_id"])
    tfile = next(out.glob("*_timeline.json"), None)
    if tfile is not None:
        g = json.loads(tfile.read_text())["groups"].get(gid)
        if g is not None and unit in ("", g["unit"]):
            return {**g, "group_id": gid}
    unit = unit or "auto"
    if unit not in ("auto", *TL.UNITS):
        raise HTTPException(400, "unit must be minute, hour or day")
    src = folder / "pulse_source.parquet"
    if not src.exists():
        raise HTTPException(404, "Run detection again to draw this group in another unit.")
    df = pl.scan_parquet(src).filter(pl.col("cluster") == cluster).collect()
    f = pl.read_parquet(folder / "pulse_features.parquet").filter(pl.col("cluster") == cluster)
    model = EG._load_model(EG.GROUP_MODEL_PATH)
    prob = model.predict(f.select(EG.G_FEATURES).to_numpy().astype(np.float64)) if model is not None and f.height \
        else np.full(f.height, np.nan)
    analyzed = ((f["messages"] >= EG.GROUP_MIN_MESSAGES) & (f["members"] >= EG.GROUP_MIN_MEMBERS)).to_numpy()
    feats = EG.timeline_features(f, [gid] * f.height, analyzed, prob)
    g = TL.compute_timelines(df.select(pl.lit(gid).alias("group_id"), "ts", "w"), feats, model, unit).get(gid)
    if g is None:
        raise HTTPException(404, "No messages")
    return {**g, "group_id": gid}


# ---------------------------------------------------------------- read
def _dataset(name: str) -> Path:
    folder = (DATA / name).resolve()
    if folder.parent != DATA.resolve() or not folder.is_dir():
        raise HTTPException(404, "No such dataset")
    return folder


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    if job_id not in JOBS:
        raise HTTPException(404, "No such job")
    return {k: v for k, v in JOBS[job_id].items()}


def _folder_bytes(folder: Path) -> int:
    return sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())


@app.get("/api/datasets")
def datasets():
    out = []
    for folder in sorted(DATA.iterdir(), reverse=True):
        meta = folder / "meta.json"
        if folder.is_dir() and meta.exists():
            out.append({**json.loads(meta.read_text()), "has_result": (folder / "map.json").exists(),
                        "busy": any(j["dataset"] == folder.name and j["status"] in ("queued", "running")
                                    for j in JOBS.values()),
                        "disk_mb": round(_folder_bytes(folder) / 1e6, 1)})
    return out


@app.delete("/api/datasets/{dataset}")
def delete_dataset(dataset: str):
    folder = _dataset(dataset)
    if any(j["dataset"] == dataset and j["status"] in ("queued", "running") for j in JOBS.values()):
        raise HTTPException(409, "This dataset is still being generated or detected")
    shutil.rmtree(folder)
    return {"deleted": dataset}


@app.get("/api/map/{dataset}")
def map_data(dataset: str):
    path = _dataset(dataset) / "map.json"
    if not path.exists():
        raise HTTPException(404, "Run detection first")
    return FileResponse(path, media_type="application/json")


@app.get("/api/tree/{dataset}/{cluster}")
def tree(dataset: str, cluster: int):
    path = _dataset(dataset) / "trees.json"
    trees = json.loads(path.read_text()) if path.exists() else {}
    if str(cluster) not in trees:
        raise HTTPException(404, "No drawing for this thread")
    return trees[str(cluster)]


@app.get("/api/download/{dataset}/{name}")
def download(dataset: str, name: str):
    folder = _dataset(dataset)
    files = {"labels.csv": folder / "labels.csv"}
    for f in (folder / "out").glob("*.json") if (folder / "out").is_dir() else []:
        files[f.name.split("_")[-1]] = f
    if name not in files or not files[name].exists():
        raise HTTPException(404, "No such file")
    return FileResponse(files[name], filename=f"{dataset}_{name}")


@app.get("/api/settings")
def settings():
    disk = shutil.disk_usage(DATA)
    return {"id_styles": GT.ID_STYLES, "free_disk_bytes": disk.free,
            "ram_bytes": os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"),
            "group_limits": {"messages": EG.GROUP_MIN_MESSAGES, "members": EG.GROUP_MIN_MEMBERS},
            "service": str(SERVICE)}


# ---------------------------------------------------------------- Python environment
@app.get("/api/env")
def env_info():
    """The virtual environment this app runs in (set up by launcher.py)."""
    import platform
    from importlib.metadata import version
    names = ['numpy', 'polars', 'numba', 'lightgbm', 'fastapi', 'uvicorn']
    pk = {}
    for n in names:
        try:
            pk[n] = version(n)
        except Exception:
            pass
    return {"mode": "app", "name": os.environ.get("LAB_ENV_NAME") or Path(sys.prefix).name,
            "python": platform.python_version(), "prefix": sys.prefix, "packages": pk}


@app.post("/api/env/setup")
def env_setup():
    """Go back to the environment setup page: hand the port back to launcher.py."""
    if RUN_LOCK.locked():
        raise HTTPException(409, "A job is running; wait until it finishes.")
    base = os.environ.get("LAB_LAUNCHER_PYTHON") or (
        (HERE / ".launcher_python").read_text().strip() if (HERE / ".launcher_python").exists() else "") \
        or shutil.which("python3") or sys.executable

    def go():
        time.sleep(0.4)
        sys.stdout.flush()
        os.execv(base, [base, str(HERE / "launcher.py"), "--setup"])
    threading.Thread(target=go, daemon=True).start()
    return {"ok": True}


app.mount("/", StaticFiles(directory=HERE / "static", html=True), name="static")

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8780))
    print(f"Echo Lab: http://127.0.0.1:{port}   (reading the service at {SERVICE})")
    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"), port=port, log_level="warning")
