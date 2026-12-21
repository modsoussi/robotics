#!/bin/sh
# Creates the environment. Re-run this if you ever delete .venv.
set -e
cd "$(dirname "$0")"
uv sync
# On macOS, mjpython looks for libpython inside .venv, but uv keeps it with the
# base Python install, so link it in.
if [ "$(uname)" = Darwin ]; then
  base="$(.venv/bin/python -c 'import sys; print(sys.base_prefix)')"
  ln -sf "$base/lib/libpython3.12.dylib" .venv/lib/libpython3.12.dylib
fi
echo "Ready. Try: uv run mjpython run.py --sliders"
