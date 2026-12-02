#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON_BIN="${PYTHON_BIN:-python3.10}"
MODE="${1:-all}"
case "$MODE" in
  product) environments=(core) ;;
  all) environments=(core asr resynthesis) ;;
  *) echo "Usage: bash tools/setup.sh [product|all]" >&2; exit 2 ;;
esac
"$PYTHON_BIN" -c 'import sys; assert sys.version_info[:2] == (3,10), "Please use Python3.10"'
for environment in "${environments[@]}"; do
  "$PYTHON_BIN" -m venv ".venv-$environment"
  ".venv-$environment/bin/python" -m pip install --upgrade pip wheel
  if [ "$environment" != resynthesis ]; then
    if [ "$(uname -s)" = Darwin ]; then
      ".venv-$environment/bin/python" -m pip install torch==2.1.2 torchaudio==2.1.2
    else
      ".venv-$environment/bin/python" -m pip install torch==2.1.2 torchaudio==2.1.2 --index-url https://download.pytorch.org/whl/cpu
    fi
  fi
done
.venv-core/bin/python -m pip install -r configs/requirements-core.lock.txt
# The full delivery already contains this pinned upstream tree.
if [ ! -f vendor/pyproject.toml ]; then
  .venv-core/bin/python tools/bootstrap_source.py
fi
PKWRAP_CPP_EXT=no .venv-core/bin/python -m pip install --no-build-isolation -e vendor -e .
if [ "$MODE" = product ]; then
  exit 0
fi
.venv-core/bin/python -m pip install -r experiments/bonus/validation/requirements-data.txt
.venv-asr/bin/python -m pip install -r configs/requirements-asr.lock.txt
.venv-resynthesis/bin/python -m pip install -r experiments/bonus/resynthesis/requirements-reader.txt
for scope in product evaluation data; do
  .venv-core/bin/python manage.py resources --scope "$scope" --verify-only
done
