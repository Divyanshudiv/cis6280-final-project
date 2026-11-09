
#!/usr/bin/env bash
# Prepare a local checkout and download the pinned Sharpa Wave hand assets.
set -euo pipefail
cd "$(dirname "$0")/.."
requirements=requirements-worldmodel-lock.txt
case "${1:-}" in
  ""|--worldmodel) ;;
  --minimal) requirements=requirements-lock.txt ;;
  *) echo "Usage: bash scripts/setup.sh [--worldmodel|--minimal]" >&2; exit 2 ;;
esac
if ! command -v uv >/dev/null 2>&1; then
  echo 'uv is required. Install it from https://docs.astral.sh/uv/getting-started/installation/ and rerun this script.' >&2
  exit 1
fi
if [[ ! -x .venv/bin/python ]]; then
  python_bin="${PYTHON_BIN:-python3}"
  if ! command -v "$python_bin" >/dev/null 2>&1; then
    echo "Python interpreter '$python_bin' not found. Install Python 3.10+ or set PYTHON_BIN to its executable." >&2
    exit 1
  fi
  "$python_bin" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else "Python 3.10 or newer is required.")'
  uv venv --python "$python_bin" .venv
fi
uv pip install --python .venv/bin/python -r "$requirements"
uv pip install --python .venv/bin/python -e . --no-deps
.venv/bin/python scripts/fetch_assets.py
.venv/bin/python -c 'from cube_pick.varied_boxes import VariedBoxEnv; VariedBoxEnv(seed=0).close()'
echo 'Environment ready. Run tests with: .venv/bin/python -m unittest discover -s tests -v'
