#!/bin/bash
# Double-click on macOS to start the converter. First run sets up a local
# Python environment in .venv (needs python3 from python.org or Homebrew).
cd "$(dirname "$0")" || exit 1
if [ ! -x .venv/bin/python ]; then
  echo "First run: creating .venv and installing numpy + PySide6 ..."
  python3 -m venv .venv && .venv/bin/pip install --upgrade pip >/dev/null && \
    .venv/bin/pip install -r requirements.txt || { echo "Setup failed"; read -r; exit 1; }
fi
exec .venv/bin/python -m h3d2fbx.gui "$@"
