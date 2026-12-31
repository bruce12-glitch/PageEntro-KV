# Figure 3 and corrected-score sanity check

**320/320 matched legacy scores; zero legacy-score drift.** All 320 private replay records passed the original merge guard against the 2,400 historical rows. The published metadata and all 320 drift CSV rows exactly matched those private outputs. Only 12 Qwen LCC scores differ under the official scorer; all other 2,388 rows retain their original scores within numerical tolerance (27 have floating-point roundoff of at most 7.105e-15). Of the 320 affected rows, 308 are unchanged. The 2,080 nonaffected scores were not rerun or replaced.

Frozen scorer: THUDM/LongBench 2e00731f8d0bff23dc4325161044d0ed8af94c1e. Model and benchmark revisions and SHA-256 are in each published record. Both models ran on L40S with PyTorch 2.5.1+cu124 / Transformers 4.49.0. Original generated strings were unavailable; matched legacy scores do not prove identical historical strings.

## Changed Qwen LCC results

| Method | Old task mean | Re-scored task mean | Changed outputs |
|---|---:|---:|---:|
| indep_mean | 60.45 | 57.75 | 3 |
| cons_mean_maxg | 57.00 | 54.35 | 3 |
| indep_pageentro | 60.40 | 57.75 | 3 |
| cons_pageentro_maxg | 56.95 | 54.30 | 3 |

Individual affected values (sample ID, method, legacy/official score):

- 9bc1f81e1a4c4b44da11ffc093a0c9fecbe5f99e4eff3aa5 / indep_mean: 21.0000 -> 0.0000
- 9bc1f81e1a4c4b44da11ffc093a0c9fecbe5f99e4eff3aa5 / indep_pageentro: 20.0000 -> 0.0000
- 9bc1f81e1a4c4b44da11ffc093a0c9fecbe5f99e4eff3aa5 / cons_mean_maxg: 19.0000 -> 0.0000
- 9bc1f81e1a4c4b44da11ffc093a0c9fecbe5f99e4eff3aa5 / cons_pageentro_maxg: 21.0000 -> 0.0000
- 14de6afab15eabeb4fec480f9d6b4db78e93e0493851cc35 / indep_mean: 22.0000 -> 0.0000
- 14de6afab15eabeb4fec480f9d6b4db78e93e0493851cc35 / indep_pageentro: 22.0000 -> 0.0000
- 14de6afab15eabeb4fec480f9d6b4db78e93e0493851cc35 / cons_mean_maxg: 23.0000 -> 0.0000
- 14de6afab15eabeb4fec480f9d6b4db78e93e0493851cc35 / cons_pageentro_maxg: 21.0000 -> 0.0000
- e6dca363f4644795057dce35d57cdbc53e1e84bea1699bbf / indep_mean: 11.0000 -> 0.0000
- e6dca363f4644795057dce35d57cdbc53e1e84bea1699bbf / indep_pageentro: 11.0000 -> 0.0000
- e6dca363f4644795057dce35d57cdbc53e1e84bea1699bbf / cons_mean_maxg: 11.0000 -> 0.0000
- e6dca363f4644795057dce35d57cdbc53e1e84bea1699bbf / cons_pageentro_maxg: 11.0000 -> 0.0000

## Corrected 15-task bars (Figure 3)

| Model / contrast | Difference | 95% paired bootstrap CI |
|---|---:|---:|
| Qwen2.5-7B / Mean | -1.270 | [-2.401, -0.309] |
| Qwen2.5-7B / Entropy | -0.185 | [-1.446, +1.032] |
| Qwen2.5-7B / Interaction | +1.085 | [-0.506, +2.962] |
| Llama-3.1-8B / Mean | +0.339 | [-0.538, +1.313] |
| Llama-3.1-8B / Entropy | -0.379 | [-1.475, +0.624] |
| Llama-3.1-8B / Interaction | -0.718 | [-1.898, +0.332] |

The gray bars are the **Re-scored 15 tasks** values in summary.csv, not the historical All 15 rows in offline/summary.csv. The colored bars are the unchanged 13-task sensitivity values. Every mean, difference and bootstrap interval was independently reconstructed from the original score logs and the merged score map, then compared against Table 4, Table 12 and the Figure 3 CSV. The 50,000 paired within-task draws use seed 20261228. The only qualitative significant sharing result remains Qwen mean pooling; all other corrected 15-task intervals include zero.

No new GPU inference was performed during this audit.
