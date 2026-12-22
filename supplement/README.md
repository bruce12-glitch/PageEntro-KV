# Page-EntroKV | Review supplement

## Reproduce the numerical analysis

Extract the archive into a writable folder. From that folder, run the following in a clean Python environment.

    python -m pip install numpy matplotlib
    python check_bounds.py
    python analyse.py

The scripts run locally without model weights, credentials, Modal or GPU access. The second analysis script writes contrasts.csv and tradeoffs.pdf into the working directory. Both outputs are included for comparison. Leave Python assertions enabled. The analysis was checked with NumPy 2.2.6 and Matplotlib 3.11.2. PDF rendering may vary by platform.

## How to read the data

- scores.csv contains 5,100 scored method-example rows. A row is identified by study, task, source index, retention percentage and method. These are repeated measurements, not 5,100 independent prompts. Full cache is always marked 100. Scores use a 0–100 scale.
- budget has 300 examples, 15 tasks, 13 conditions per example. The 20% and full controls come from the original LongBench evaluation. The other budgets come from the reference-decoder sweep. The earlier failed batched prototype contributes no scores.
- baseline and sink each contain 60 examples drawn from the original cohort. They reuse tasks and indices. Compare methods within a study. controls.csv contains realized prefix fractions, token-input hashes and hashes of the stored output strings for the budget and baseline runs. The dropped column is available for the original cohort. No benchmark texts, prompts from individual records or generated answers are needed for these checks.
- qwen and llama each contain the same 30 new examples across six tasks. E1, E32 and M32 correspond to entropy_w1_tail0, entropy_w32_tail0 and mean_w32_tail0. The adaptive comparison was run only on Qwen. pilot.csv gives just the 12 paired preliminary observations used in the window comparison at 5%.
- In contrasts.csv the difference is method minus control. Percentile intervals resample matched differences within task 20,000 times with seed 42. The tasks are fixed. Full comparisons use the full-cache score even when the first method has a smaller budget.
- Table 1 uses both Qwen group and prompt CSVs. The snapkv suffix here denotes a 32-row token replay, distinct from the token baseline in the task comparison. The stored bound flags refer to the original replay checks. check_bounds.py separately tests the tree bound on finite set families. It also checks the mean-Jaccard bound directly on the recorded rows.
- Tables 2 and 3 use scores.csv and controls.csv. Table 4 uses the native and YaRN prompt files with central depths only. Table 5 uses timing files. Each of the two JSON files contains 18 trials recorded at four checkpoints each. Replicates share inputs. The throughput and total-time comparisons use separate medians. Table 6 uses the ablation JSON files. Hard and mechanism summaries include the distractor, page-size and sink checks.

## Implementation and limits

The code folder contains the experiment scripts, the LongBench metric implementation, prompt templates, generation settings and the accompanying LongBench license. Historical theorem and table numbers inside source comments refer to an earlier working draft. The definitions in the manuscript and check_bounds.py use the current numbering.

The core algorithms are in page_entrokv_phase1.py, page_entrokv_ablation.py, longbench_phase5.py, mechanism_phase7.py, baseline_phase8.py and needle_phase6.py. The modal_ scripts document orchestration and configuration. They refer to an existing volume and earlier run directories. They are not a standalone launch command for a new account. Running them may incur cloud charges. A new GPU run requires obtaining the model and dataset under their own access terms, setting up storage, and pointing the dependent stages at the newly created directories. No account secrets or model weights are provided. For a rerun pin the model revisions below, since the original preparation scripts can fetch a moving default revision.

- Qwen/Qwen2.5-1.5B-Instruct 989aa7980e4cf806f80c7fef2b1adb7bc71aa306
- Qwen/Qwen2.5-7B-Instruct a09a35458c702b33eeacc393d103063234e8bc28
- meta-llama/Llama-3.1-8B-Instruct 0e9e39f249a16976918f6564b8830bc894c89659
- zai-org/LongBench 5e628be450b7e67fb7ae6e201bd6d8f7056f7672

The logged GPU environment used Python 3.11, PyTorch 2.8.0, Transformers 4.57.3 and Accelerate 1.12.0. The task metric environment used rouge 1.0.1, fuzzywuzzy 0.18.0 and jieba 0.42.1. The local analysis reconstructs the reported statistics from recorded scores. It does not regenerate text or test native serving.
