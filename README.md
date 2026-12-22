# Page-EntroKV

Hardware-aligned, entropy-weighted KV-cache eviction under grouped-query attention (GQA).

This repository contains a single canonical copy of the reference PyTorch module, the TMLR manuscript source, the evaluation and Modal scripts, and all logged results with no duplicate code, stub baselines, or superseded pilot logs.

## Repository layout

- `page_entrokv/` — Minimal importable PyTorch reference module (`PageEntroKVGroupPooler` in `core.py`, `largest_remainder_quotas` in `allocator.py`).
- `paper/` — Canonical TMLR manuscript source (`Page-EntroKV.tex`, `tmlr.sty`).
- `supplement/` — Self-contained review supplement (scripts, logged data, and figure):
  - `check_bounds.py` — Finite consistency checks for Theorem 1, sink isolation, and group-row invariants (CPU only, no model weights required).
  - `analyse.py` — Reproduces `contrasts.csv` and `tradeoffs.pdf` from the logged CSV/JSON files (CPU only, no model weights required).
  - `code/` — Canonical experiment, LongBench, needle, mechanism, ablation, baseline, and Modal runner scripts (single copy of `page_entrokv_phase1.py`).
  - `*.csv`, `*.json` — Logged evaluation results (`scores.csv`, `controls.csv`, `contrasts.csv`, `pilot.csv`, `ablation-*.json`, `hard-*.json`, `mechanism-*.json`, `timing-*.json`, `*-group_rows.csv`, `*-prompt_rows.csv`).
  - `tradeoffs.pdf` — Generated plot matching the manuscript.

## Quick reproduction (CPU only)

```bash
python -m pip install numpy matplotlib
cd supplement
python check_bounds.py
python analyse.py
```

Both scripts run locally without model weights, credentials, Modal, or GPU access. See `supplement/README.md` for full data descriptions.

## Using the reference module

```bash
pip install -r requirements.txt
```

```python
from page_entrokv import PageEntroKVGroupPooler, largest_remainder_quotas
```
