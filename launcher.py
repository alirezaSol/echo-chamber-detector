#!/usr/bin/env python3
"""
Echo Lab launcher -- sets up the Python environment, then starts Echo Lab.

Uses only the Python standard library, so it runs before any package is installed.

    ./start.sh                     # or: python3 launcher.py

The page at http://127.0.0.1:8780 asks for an environment name, creates a virtual
environment in envs/<name>, installs the packages in requirements.txt and starts the app
inside it. Next time, start.sh goes straight to the app with the last environment used.
Run `python3 launcher.py --setup` (or press "Change" in the app) to get back here.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENVS = HERE / "envs"
STATIC = HERE / "static"
ACTIVE = HERE / ".active_env"                 # name of the environment used last
BASE_PYTHON = HERE / ".launcher_python"       # the Python that runs this launcher (to come back here)
READY = ".lab_ready"                          # marker inside a finished environment
APP = "Echo Lab"
PORT = int(os.environ.get("PORT", 8780))
HOST = os.environ.get("HOST", "127.0.0.1")
IMPORTS = ['numpy', 'polars', 'numba', 'lightgbm', 'fastapi', 'uvicorn']
MIN_PY = (3, 10)
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,39}$")
PAGES = {"/": "setup.html", "/setup.html": "setup.html", "/setup.js": "setup.js", "/style.css": "style.css"}
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
         ".css": "text/css; charset=utf-8"}

STATE = {"busy": False, "env": None, "step": "", "progress": 0.0, "log": [], "error": None, "done": False}
LOCK = threading.Lock()
SERVER: ThreadingHTTPServer | None = None


# ------------------------------------------------------------------ helpers
def _log(line: str) -> None:
    line = line.rstrip()
    if line:
        STATE["log"].append(line)
        del STATE["log"][:-400]


def _step(progress: float, text: str) -> None:
    STATE["progress"], STATE["step"] = progress, text
    _log(f"── {text}")


def _env_python(name: str) -> Path:
    return ENVS / name / "bin" / "python"


def _version_of(exe: str) -> tuple[str | None, bool]:
    """(x.y.z, has the venv module) of a Python executable."""
    code = "import sys\ntry:\n import venv, ensurepip\n ok=1\nexcept Exception:\n ok=0\n" \
           "print('%d.%d.%d' % sys.version_info[:3], ok)"
    try:
        out = subprocess.run([exe, "-c", code], capture_output=True, text=True, timeout=15).stdout.split()
        return out[0], out[1] == "1"
    except Exception:
        return None, False


def find_pythons() -> list[dict]:
    """Python 3 interpreters on this computer, newest first."""
    names = [sys.executable, "python3"] + [f"python3.{m}" for m in range(20, 7, -1)]
    seen, found = set(), []
    for n in names:
        exe = shutil.which(n) if os.sep not in n else n
        if not exe:
            continue
        real = os.path.realpath(exe)
        if real in seen:
            continue
        seen.add(real)
        ver, has_venv = _version_of(exe)
        if not ver:
            continue
        vt = tuple(int(x) for x in ver.split("."))
        ok = vt[:2] >= MIN_PY and has_venv
        why = None if ok else (f"needs Python {MIN_PY[0]}.{MIN_PY[1]} or newer" if vt[:2] < MIN_PY
                               else f"the venv module is missing (install the python{vt[0]}.{vt[1]}-venv package)")
        found.append({"path": exe, "version": ver, "ok": ok, "why": why, "_v": vt})
    found.sort(key=lambda p: (not p["ok"], [-x for x in p["_v"]]))
    for p in found:
        p.pop("_v")
    return found


def list_envs() -> list[dict]:
    out = []
    if ENVS.is_dir():
        for d in sorted(ENVS.iterdir()):
            if not (d / "pyvenv.cfg").exists():
                continue
            info = {}
            if (d / READY).exists():
                try:
                    info = json.loads((d / READY).read_text())
                except Exception:
                    info = {}
            out.append({"name": d.name, "ready": (d / READY).exists(), "python": info.get("python"),
                        "packages": info.get("packages", {}), "created": info.get("created")})
    return out


def _run(cmd: list[str]) -> int:
    """Run a command, streaming its output into the log."""
    _log("$ " + " ".join(os.path.relpath(c, HERE) if c.startswith(str(HERE)) else c for c in cmd))
    p = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         env={**os.environ, "PIP_DISABLE_PIP_VERSION_CHECK": "1", "PYTHONUNBUFFERED": "1"})
    for line in p.stdout:
        _log(line)
        if line.startswith(("Collecting", "Downloading", "Installing collected")):
            STATE["progress"] = min(STATE["progress"] + 0.02, 0.86)
    return p.wait()


def _check(py: Path) -> tuple[bool, str, dict]:
    """Import every package the app needs; return (ok, error text, versions)."""
    code = ("import importlib, json, sys\nfrom importlib.metadata import version\n"
            f"mods = {IMPORTS!r}\n"
            "for m in mods: importlib.import_module(m)\n"
            "names = {}\n"
            "print(json.dumps({'python': '%d.%d.%d' % sys.version_info[:3], "
            "'packages': {names.get(m, m): version(names.get(m, m)) for m in mods}}))")
    r = subprocess.run([str(py), "-c", code], capture_output=True, text=True, timeout=300)
    if r.returncode:
        return False, (r.stderr or r.stdout).strip().splitlines()[-1] if (r.stderr or r.stdout).strip() else "import failed", {}
    return True, "", json.loads(r.stdout.strip().splitlines()[-1])


def install(name: str, python: str) -> None:
    env = ENVS / name
    try:
        STATE.update(busy=True, env=name, error=None, done=False, log=[], progress=0.0)
        _step(0.03, f"Creating the virtual environment '{name}' with Python {_version_of(python)[0]}")
        ENVS.mkdir(exist_ok=True)
        if _run([python, "-m", "venv", str(env)]):
            raise RuntimeError("Could not create the virtual environment. Make sure the venv module of this "
                               "Python is installed (the python3-venv package), then try again.")
        py = _env_python(name)
        _step(0.12, "Updating pip")
        _run([str(py), "-m", "pip", "install", "--upgrade", "pip"])
        _step(0.18, "Installing the packages in requirements.txt (this downloads about 150 MB)")
        if _run([str(py), "-m", "pip", "install", "-r", str(HERE / "requirements.txt")]):
            _step(0.5, "The exact versions are not available for this Python; installing the closest "
                       "compatible versions (requirements-compatible.txt)")
            if _run([str(py), "-m", "pip", "install", "-r", str(HERE / "requirements-compatible.txt")]):
                raise RuntimeError("pip could not install the packages. Check the internet connection "
                                   "and the log above, then try again.")
        _step(0.9, "Checking that every package loads")
        ok, err, info = _check(py)
        if not ok:
            hint = (" LightGBM needs the OpenMP runtime: install the libgomp1 package and press "
                    "\"Repair\".") if "libgomp" in err or "lightgbm" in err.lower() else ""
            raise RuntimeError(f"A package failed to load: {err}.{hint}")
        info["created"] = time.strftime("%Y-%m-%d %H:%M")
        (env / READY).write_text(json.dumps(info, indent=2))
        ACTIVE.write_text(name)
        _step(1.0, f"Done: environment '{name}' is ready (Python {info['python']}, "
                   + ", ".join(f"{k} {v}" for k, v in info["packages"].items()) + ")")
        STATE["done"] = True
    except Exception as e:  # noqa: BLE001
        STATE["error"] = str(e)
        _log(f"✗ {e}")
    finally:
        STATE["busy"] = False


def start_app(name: str) -> None:
    """Replace this launcher with the app, running inside the environment, on the same port."""
    py = _env_python(name)
    ACTIVE.write_text(name)
    BASE_PYTHON.write_text(sys.executable)
    env = {**os.environ, "PORT": str(PORT), "HOST": HOST, "LAB_ENV_NAME": name,
           "LAB_LAUNCHER_PYTHON": sys.executable, "VIRTUAL_ENV": str(ENVS / name),
           "PATH": f"{ENVS / name / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}"}
    if SERVER is not None:
        SERVER.server_close()
    sys.stdout.flush()
    os.execve(str(py), [str(py), str(HERE / "server.py")], env)


# ------------------------------------------------------------------ web page
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # quiet
        pass

    def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=False).encode())

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        try:
            return json.loads(self.rfile.read(n) or b"{}")
        except Exception:
            return {}

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in PAGES:
            f = STATIC / PAGES[path]
            return self._send(200, f.read_bytes(), TYPES[f.suffix])
        if path == "/api/env/status":
            return self._json({"mode": "setup", "app": APP, "envs": list_envs(),
                               "active": ACTIVE.read_text().strip() if ACTIVE.exists() else None,
                               "requirements": [l.strip() for l in (HERE / "requirements.txt").read_text().splitlines()
                                                if l.strip() and not l.startswith("#")],
                               "state": STATE})
        if path == "/api/env/pythons":
            return self._json({"pythons": find_pythons()})
        if path.startswith("/api/"):
            return self._json({"detail": "The app is not running yet; set up the environment first."}, 503)
        return self._send(404, b"not found", "text/plain")

    def do_POST(self):
        path, body = self.path.split("?")[0], self._body()
        name = str(body.get("name", "")).strip()
        if path == "/api/env/create":
            if not NAME_RE.match(name):
                return self._json({"detail": "Use 1-40 letters, digits, '.', '_' or '-' (start with a letter or digit)."}, 400)
            if (ENVS / name).exists():
                return self._json({"detail": f"An environment called '{name}' already exists."}, 409)
            python = str(body.get("python") or "")
            if python not in {p["path"] for p in find_pythons() if p["ok"]}:
                return self._json({"detail": "Choose one of the listed Python versions."}, 400)
            with LOCK:
                if STATE["busy"]:
                    return self._json({"detail": "An installation is already running."}, 409)
                STATE["busy"] = True
            threading.Thread(target=install, args=(name, python), daemon=True).start()
            return self._json({"ok": True})
        if path == "/api/env/repair":
            env = ENVS / name
            if not (env / "pyvenv.cfg").exists():
                return self._json({"detail": "No such environment."}, 404)
            with LOCK:
                if STATE["busy"]:
                    return self._json({"detail": "An installation is already running."}, 409)
                STATE["busy"] = True
            py = None
            try:
                py = (env / "pyvenv.cfg").read_text().split("executable = ")[1].splitlines()[0].strip()
            except Exception:
                pass
            py = py or sys.executable
            shutil.rmtree(env, ignore_errors=True)
            threading.Thread(target=install, args=(name, py), daemon=True).start()
            return self._json({"ok": True})
        if path == "/api/env/delete":
            env = ENVS / name
            if STATE["busy"] or not NAME_RE.match(name) or not (env / "pyvenv.cfg").exists():
                return self._json({"detail": "Cannot remove this environment now."}, 400)
            shutil.rmtree(env, ignore_errors=True)
            if ACTIVE.exists() and ACTIVE.read_text().strip() == name:
                ACTIVE.unlink()
            return self._json({"ok": True})
        if path == "/api/env/start":
            if STATE["busy"] or not (ENVS / name / READY).exists():
                return self._json({"detail": "This environment is not ready."}, 400)
            ok, err, _ = _check(_env_python(name))
            if not ok:
                return self._json({"detail": f"A package failed to load ({err}). Press \"Repair\"."}, 400)
            self._json({"ok": True})
            threading.Thread(target=lambda: (time.sleep(0.4), start_app(name)), daemon=True).start()
            return None
        return self._json({"detail": "not found"}, 404)


def main() -> None:
    global SERVER
    BASE_PYTHON.write_text(sys.executable)
    if "--setup" not in sys.argv and ACTIVE.exists():
        name = ACTIVE.read_text().strip()
        if (ENVS / name / READY).exists() and _check(_env_python(name))[0]:
            print(f"{APP}: starting with environment '{name}' on http://{HOST}:{PORT}")
            start_app(name)
    SERVER = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"{APP} setup: http://{HOST}:{PORT}   (Ctrl+C to stop)")
    try:
        SERVER.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
