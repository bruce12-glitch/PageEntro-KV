#!/bin/sh
set -eu
cd "$(dirname "$0")"
python offline/audit.py
python offline/check_bounds.py
python offline/sensitivity.py --logs path_a/logs --pooling artifacts/qwen7b_paired20_300ex.jsonl
python path_a/test_merge.py
