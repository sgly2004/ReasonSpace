#!/usr/bin/env bash
# Replay the reviewed Issue 1 protocol in an empty working directory.
set -euo pipefail
: "${MODEL:?Set MODEL to the absolute path of the frozen Qwen weights}"
: "${CUDA_VISIBLE_DEVICES:?Select the authorized shared GPU}"
: "${RUN_DIR:?Set RUN_DIR to a new experiment directory}"
source_root=$(cd "$(dirname "$0")/.." && pwd)
mkdir "$RUN_DIR"
cd "$RUN_DIR"
cp -R "$source_root/scripts" "$source_root/tests" .
export PYTHONPATH=scripts
python3 scripts/data.py
python3 tests/check.py
python3 scripts/embed.py "$MODEL" --smoke
python3 scripts/models.py
python3 scripts/embed.py "$MODEL"
python3 scripts/e1.py
python3 scripts/e2.py
python3 scripts/evaluate.py
python3 scripts/verify.py
