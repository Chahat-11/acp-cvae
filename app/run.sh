#!/bin/bash
# Start the web UI.  Open http://127.0.0.1:5055
#
# The venv was created at an older path, so its console scripts (pip, flask,
# jupyter) have stale shebangs. Calling .venv/bin/python directly works, which
# is what this does.
set -e
cd "$(dirname "$0")/.."

if [ ! -f .venv/bin/python ]; then
  echo "No .venv found. See README for setup." >&2
  exit 1
fi

.venv/bin/python -c "import flask" 2>/dev/null || {
  echo "Installing flask into .venv ..."
  .venv/bin/python -m pip install -q flask
}

exec env PYTHONPATH=src .venv/bin/python app/server.py "$@"
