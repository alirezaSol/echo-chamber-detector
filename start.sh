#!/usr/bin/env bash
# Start Echo Lab on http://127.0.0.1:8780 and open it in the browser.
# The first time, the page sets up the Python environment; after that it starts the app directly.
#   ./start.sh            start (the last environment used, or the setup page)
#   ./start.sh --setup    always open the environment setup page
# Set PORT to use another port, PYTHON to use another Python for the launcher,
# NO_BROWSER=1 to not open the browser.
cd "$(dirname "$0")" || exit 1
PY="${PYTHON:-python3}"
PORT="${PORT:-8780}"
export PORT
if ! command -v "$PY" >/dev/null 2>&1; then
  echo "Python 3 was not found. Install Python 3.10 or newer and try again." >&2
  exit 1
fi
if [ -z "$NO_BROWSER" ]; then
  (
    sleep 2
    URL="http://127.0.0.1:${PORT}"
    if command -v xdg-open >/dev/null 2>&1; then xdg-open "$URL" >/dev/null 2>&1
    elif command -v open >/dev/null 2>&1; then open "$URL"
    else echo "Open $URL in your browser."; fi
  ) &
fi
exec "$PY" launcher.py "$@"
