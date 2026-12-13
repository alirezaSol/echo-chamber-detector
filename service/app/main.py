"""
Echo-chamber detection service (FastAPI + Swagger at /docs).

Input: a CSV with `source` (message id), `destination` (the message it replies to) and
either `text` (Persian message text; agreement is computed with the keyword list) or
`weight` (agreement given, -1..1 -- the original cognitive GraphProcessorAPI contract);
or chat groups: one CSV / JSON / NDJSON / Parquet file of messages (columns sender_id,
timestamp, text; optional group_id, message_id, reply_to; any time format), or a Telegram
Desktop JSON export (result.json, a folder of them or a .zip) -- every group is
one cluster.
Output: the same two JSON files (<anthology>_nodes.json and <anthology>_metrics.json)
and the same response fields (groups: plus <anthology>_groups.json).

  POST /process     run now and wait (small and medium files)
  POST /jobs        run in the background, poll GET /jobs/{job_id} (big files)
  GET  /results/{job_id}/nodes | /metrics   download the two files
"""

from __future__ import annotations

import os
import shutil
import threading
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from echo_engine.processor import EchoChamberProcessor
from echo_engine.v2 import DEFAULT_MODEL_PATH

DATA_DIR = Path(os.environ.get("DATA_DIR", "/data"))
UPLOADS, RESULTS = DATA_DIR / "uploads", DATA_DIR / "results"
for d in (UPLOADS, RESULTS):
    d.mkdir(parents=True, exist_ok=True)
JOBS: dict[str, dict] = {}
ENGINE_HELP = ("`auto` (recommended): in memory when the file fits the memory budget (env ECHO_MEMORY_GB, "
               "default 6), otherwise chunked. `memory`: fastest, needs RAM ~5x the CSV size. `chunked`: "
               "bounded RAM for any size, temporary files on disk. Same output either way.")
LOCK = threading.Lock()                      # one heavy run at a time

app = FastAPI(
    title="Echo-Chamber Detection Service",
    version="2.3.0",
    description=(
        "Finds reply threads that behave like echo chambers.\n\n"
        "**Input CSV**, either form:\n"
        "- raw messages (end to end): `source` (message id), `destination` (the message it replies to; "
        "empty for a thread's first message), `text` (Persian message text) -- agreement is computed "
        "with the Persian keyword list;\n"
        "- agreement given: `source`, `destination`, `weight` (-1..1), the original contract.\n\n"
        "`id` / `replied_to_id` are accepted as column names too. Rows with an empty id are skipped.\n\n"
        "**Chat groups** (Telegram, WhatsApp-style): one file of messages -- **CSV, JSON (a list of "
        "messages or `{\"messages\": [...]}`), NDJSON or Parquet** -- with the columns "
        "`sender_id`, `timestamp`, `text` (required), `group_id` (optional: "
        "without it the whole file is one group), `message_id` + `reply_to` (optional; any text). "
        "`timestamp` can be any common format, detected from the data -- unix s/ms, ISO-8601, US or "
        "European dates, 12-hour clocks, Twitter, RFC-2822, Telegram, Excel serial days or Jalali dates "
        "(Persian or Latin digits). Rows without a readable time or sender are skipped. "
        "A Telegram Desktop JSON export (`result.json`, a `.zip` or a folder of them) works too. "
        "Each whole group is one cluster; most messages need no reply link (who answers whom is inferred "
        "from timing). The same chat exported several times is merged. Extra output "
        "`<anthology>_groups.json`: cluster -> group id, name, messages, members.\n\n"
        "**Output:** the same two JSON files as the original service: `<anthology>_nodes.json` "
        "(`id, partition, is_echo_chamber, color` per message) and `<anthology>_metrics.json` "
        "(16 metrics per thread).\n\n"
        "**mode** `v2` (default): thread root as centre, exact diameter, trained verdict, nodes "
        "coloured correctly. `legacy`: byte-identical to the original output."
    ),
)


class Statistics(BaseModel):
    nodes_processed: int
    edges_processed: int
    clusters_found: int
    processing_time_seconds: float


class ProcessResponse(BaseModel):
    status: str
    id: str | None = Field(None, description="Echoes the `id` you sent (the original API's anthology id)")
    job_id: str
    anthology_name: str
    nodes_data_json_path: str
    metrics_json_path: str
    groups_json_path: str | None = Field(None, description="Chat groups only: cluster -> group id, name, size")
    reports_json_path: str | None = Field(None, description="mode v2: cluster -> a short Persian report paragraph")
    statistics: Statistics
    details: dict = Field(..., description="Mode, method, number of echo-chamber threads, time per step")


class JobStatus(BaseModel):
    job_id: str
    status: str = Field(..., description="queued | running | done | error")
    progress: float
    message: str
    result: ProcessResponse | None = None
    error: str | None = None


def _input_path(file: UploadFile | None, csv_path: str | None, job_id: str) -> Path:
    if file is not None and file.filename:
        ext = Path(file.filename).suffix.lower()
        dest = UPLOADS / f"{job_id}{ext if ext in ('.csv', '.json', '.zip', '.parquet', '.ndjson', '.jsonl') else '.csv'}"
        with open(dest, "wb") as f:
            shutil.copyfileobj(file.file, f, length=16 << 20)
        return dest
    if csv_path:
        p = Path(csv_path)
        if not (p.is_file() or p.is_dir()):
            raise HTTPException(400, f"File or folder not found on the server: {csv_path}")
        return p
    raise HTTPException(400, "Send a file (`file`: CSV, JSON, NDJSON, Parquet, Telegram result.json or .zip) or a path on the server (`csv_path`).")


TIME_UNIT_HELP = ("Chat groups only: time slot of the per-group timeline (echo intensity over time), "
                  "downloadable at /results/{job_id}/timeline: auto (each group gets the unit that fits how "
                  "often it writes), minute, hour or day")
TIME_UNIT_PATTERN = "^(auto|minute|hour|day)$"


def _run(job_id: str, path: Path, anthology: str, mode: str, ref_id: str | None, on_step=None,
         engine: str = "auto", time_unit: str | None = "auto") -> dict:
    with LOCK:
        proc = EchoChamberProcessor(anthology, on_step=on_step)
        out = RESULTS / job_id
        try:
            res = proc.process(str(path), str(out), mode=mode, engine=engine, time_unit=time_unit)
        except ValueError as e:
            raise HTTPException(400, str(e))
        finally:
            if path.parent == UPLOADS:
                path.unlink(missing_ok=True)
    return {"status": "SUCCESS", "id": ref_id, "job_id": job_id, "anthology_name": proc.antology_name(),
            **{k: res[k] for k in ("nodes_data_json_path", "metrics_json_path", "statistics", "details")},
            "groups_json_path": res.get("groups_json_path"), "reports_json_path": res.get("reports_json_path")}


@app.get("/health", tags=["health"])
def health():
    return {"status": "ok", "model_available": os.path.exists(DEFAULT_MODEL_PATH)}


@app.post("/process", response_model=ProcessResponse, tags=["echo chamber"])
def process(file: UploadFile | None = File(None, description="CSV, JSON, NDJSON or Parquet of messages; or Telegram result.json / .zip of exports"),
            csv_path: str | None = Form(None, description="...or a file / folder path already on the server"),
            anthology: str = Query("id:replied_to_id", description="Names the output files, as in the original"),
            mode: str = Query("v2", pattern="^(v2|legacy)$"),
            id: str | None = Query(None, description="Optional reference echoed back"),
            engine: str = Query("auto", pattern="^(auto|memory|chunked)$", description=ENGINE_HELP),
            time_unit: str = Query("auto", pattern=TIME_UNIT_PATTERN, description=TIME_UNIT_HELP)):
    """Run the whole pipeline and wait for the result."""
    job_id = uuid.uuid4().hex[:12]
    path = _input_path(file, csv_path, job_id)
    return _run(job_id, path, anthology, mode, id, engine=engine, time_unit=time_unit)


@app.post("/jobs", response_model=JobStatus, tags=["echo chamber"])
def start_job(file: UploadFile | None = File(None), csv_path: str | None = Form(None),
              anthology: str = Query("id:replied_to_id"), mode: str = Query("v2", pattern="^(v2|legacy)$"),
              id: str | None = Query(None),
              engine: str = Query("auto", pattern="^(auto|memory|chunked)$", description=ENGINE_HELP),
              time_unit: str = Query("auto", pattern=TIME_UNIT_PATTERN, description=TIME_UNIT_HELP)):
    """Start the pipeline in the background (for big files); poll GET /jobs/{job_id}."""
    job_id = uuid.uuid4().hex[:12]
    path = _input_path(file, csv_path, job_id)
    job = {"job_id": job_id, "status": "queued", "progress": 0.0, "message": "Waiting…", "result": None, "error": None}
    JOBS[job_id] = job

    def step(p, m):
        job.update(progress=round(p, 3), message=m)

    def work():
        job.update(status="running", message="Reading the CSV…", progress=0.02)
        try:
            job["result"] = _run(job_id, path, anthology, mode, id, step, engine, time_unit)
            job.update(status="done", progress=1.0, message="Done")
        except HTTPException as e:
            job.update(status="error", error=str(e.detail))
        except Exception as e:
            job.update(status="error", error=f"{type(e).__name__}: {e}")
    threading.Thread(target=work, daemon=True).start()
    return job


@app.get("/jobs/{job_id}", response_model=JobStatus, tags=["echo chamber"])
def job_status(job_id: str):
    if job_id not in JOBS:
        raise HTTPException(404, "No such job")
    return JOBS[job_id]


@app.get("/results/{job_id}/{which}", tags=["echo chamber"])
def download(job_id: str, which: str):
    """Download `nodes`, `metrics`, `reports` (mode v2) or (chat groups) `groups` and `timeline` JSON of a
    finished run. The timeline holds, per group, the echo intensity of every time slot (`points`: [slot start
    in UTC, value, messages]): the group model's echo score of that moment, 0 to 1 (0.5 = decision line),
    null when the slot has no answers."""
    if which not in ("nodes", "metrics", "groups", "reports", "timeline") or not job_id.isalnum():
        raise HTTPException(404, "Use /results/{job_id}/nodes, /metrics, /reports, /groups or /timeline")
    folder = RESULTS / job_id
    files = list(folder.glob(f"*_{which}.json")) if folder.is_dir() else []
    if not files:
        raise HTTPException(404, "No such result")
    return FileResponse(files[0], media_type="application/json", filename=files[0].name)
