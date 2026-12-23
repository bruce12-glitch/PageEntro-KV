import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(r"C:\Users\iambr\PageEntro-KV")
SUPP = Path(r"C:\Users\iambr\Documents\Codex\2026-12-19\new-chat-4\submission\supplement")

try:
    import pandas as pd
except ImportError:
    pd = None

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None


# ------------------------------------------------------------
# 1. TRACK 0: Legacy Pilot CSV Row Counts & Headers
# ------------------------------------------------------------
print("\n============================================================")
print("[1] TRACK 0: Legacy Pilot CSVs (artifacts\\logs)")
print("============================================================")
for name in [
    "experiment_1_structural_bounds_real.csv",
    "experiment_2_sink_masquerade.csv",
    "experiment_3_niah_summary.csv",
    "experiment_5_longbench_summary.csv",
]:
    p = BASE / "artifacts" / "logs" / name
    if not p.exists():
        print(f"  MISSING: {p}")
        continue
    with p.open("r", encoding="utf-8", errors="replace", newline="") as f:
        rows = list(csv.reader(f))
    header = rows[0] if rows else []
    data_rows = max(0, len(rows) - 1)
    print(f"  {name}: {data_rows} data rows | cols={header}")
    if data_rows > 0:
        print(f"    sample row 1: {rows[1][:8]}")


# ------------------------------------------------------------
# 2. TRACK 2: 1,200-row Shared-Prefill JSONL & CSV Inspection
# ------------------------------------------------------------
print("\n============================================================")
print("[2] TRACK 2: Shared-Prefill JSONL (results\\qwen7b_paired20_300ex.jsonl)")
print("============================================================")
jsonl_path = BASE / "results" / "qwen7b_paired20_300ex.jsonl"
if jsonl_path.exists():
    records = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    print(f"  Total records: {len(records)}")
    if records:
        print(f"  Row 0 keys: {list(records[0].keys())}")
        print(f"  Row 0 preview: { {k: str(v)[:40] for k, v in records[0].items()} }")

        # Auto-detect common key names
        kset = set(records[0].keys())
        pick = lambda cands: next((c for c in cands if c in kset), None)
        task_k = pick(["task", "dataset", "subset", "task_name"])
        id_k = pick(["prompt_id", "example_id", "id", "key", "sample_id", "idx", "sample_idx"])
        pol_k = pick(["method", "policy", "operator", "name", "mode"])
        hash_k = pick(["input_hash", "token_hash", "sha256", "prompt_hash", "input_sha256"])
        score_k = pick(["score", "metric", "value", "task_score"])
        ret_k = pick(["retained_tokens", "kept_tokens", "valid_tokens", "kv_len", "n_kept", "actual_retention", "retention"])
        fb_k = pick(["fallback", "used_fallback", "low_var_fallback", "max_fallback"])

        print(f"  Detected -> task={task_k}, id={id_k}, policy={pol_k}, hash={hash_k}, score={score_k}, ret={ret_k}, fallback={fb_k}")

        if pol_k:
            print(f"  Policy counts: {dict(Counter(r.get(pol_k) for r in records))}")
        if task_k:
            tc = Counter(r.get(task_k) for r in records)
            print(f"  Unique tasks: {len(tc)} | min/max rows per task: {min(tc.values())}/{max(tc.values())}")
        if fb_k:
            print(f"  Fallback counts: {dict(Counter(r.get(fb_k) for r in records))}")

        # Group by (task, id) if possible to verify 4 policies + matching hash/retention
        if task_k and id_k and pol_k:
            by_key = defaultdict(list)
            for r in records:
                by_key[(r.get(task_k), r.get(id_k))].append(r)
            print(f"  Unique (task, id) prompt keys: {len(by_key)}")
            pol_sets = Counter(len({r.get(pol_k) for r in grp}) for grp in by_key.values())
            print(f"  Distinct policies per prompt key: {dict(pol_sets)}")
            if hash_k:
                mism_h = sum(1 for grp in by_key.values() if len({r.get(hash_k) for r in grp}) > 1)
                print(f"  Prompt keys with hash mismatch across policies: {mism_h}")
            if ret_k:
                mism_r = sum(1 for grp in by_key.values() if len({r.get(ret_k) for r in grp}) > 1)
                print(f"  Prompt keys with retention mismatch across policies: {mism_r}")

            # Compute macro means + ALL 6 pairwise within-task bootstrap 95% CIs (10,000 draws, seed 42)
            if score_k and len(by_key) > 0:
                policies = sorted({r.get(pol_k) for r in records})
                tasks = sorted({r.get(task_k) for r in records})
                # table[task][id][policy] = score
                task_data = defaultdict(lambda: defaultdict(dict))
                for r in records:
                    task_data[r[task_k]][r[id_k]][r[pol_k]] = float(r[score_k])

                print("\n  Macro means (equal task weight, 0-100 scale check):")
                sample_max = max(float(r[score_k]) for r in records)
                scale = 100.0 if sample_max <= 1.5 else 1.0
                for pol in policies:
                    tmeans = []
                    for t in tasks:
                        vals = [v[pol] * scale for v in task_data[t].values() if pol in v]
                        if vals:
                            tmeans.append(sum(vals) / len(vals))
                    print(f"    {pol}: {sum(tmeans)/len(tmeans):.4f} (tasks={len(tmeans)})")

                print("\n  All 6 pairwise contrasts (within-task bootstrap, 10,000 draws, seed=42):")
                rng = random.Random(42)
                # Precompute per-task aligned lists
                for i in range(len(policies)):
                    for j in range(i + 1, len(policies)):
                        pa, pb = policies[i], policies[j]
                        per_task_diffs = []
                        for t in tasks:
                            diffs = [
                                (v[pa] - v[pb]) * scale
                                for v in task_data[t].values()
                                if pa in v and pb in v
                            ]
                            per_task_diffs.append(diffs)
                        obs = sum(sum(d) / len(d) for d in per_task_diffs if d) / len(per_task_diffs)
                        n_boot = 10000
                        boots = []
                        for _ in range(n_boot):
                            tm = 0.0
                            for d in per_task_diffs:
                                nd = len(d)
                                tm += sum(d[rng.randrange(nd)] for _ in range(nd)) / nd
                            boots.append(tm / len(per_task_diffs))
                        boots.sort()
                        lo = boots[int(0.025 * (n_boot - 1))]
                        hi = boots[int(0.975 * (n_boot - 1))]
                        print(f"    {pa} - {pb}: {obs:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")
else:
    print(f"  MISSING: {jsonl_path}")

tcsv = BASE / "results" / "table_paired20_qwen7b.csv"
if tcsv.exists():
    print(f"\n  Contents of {tcsv.name}:")
    print("  " + tcsv.read_text(encoding="utf-8", errors="replace").replace("\n", "\n  "))


# ------------------------------------------------------------
# 3. TRACK 1: qwen7b-group_rows.csv & timing-32160.json
# ------------------------------------------------------------
print("\n============================================================")
print("[3] TRACK 1: Supplement Audit (qwen7b-group_rows.csv & timing-32160.json)")
print("============================================================")
gr_path = SUPP / "qwen7b-group_rows.csv"
if gr_path.exists():
    with gr_path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        grows = list(reader)
        cols = reader.fieldnames or []
    print(f"  qwen7b-group_rows.csv: {len(grows)} rows | cols={cols}")
    if grows:
        print(f"  Row 0: {dict(list(grows[0].items())[:10])}")

    if pd is not None:
        df = pd.read_csv(gr_path)
        uor_col = next((c for c in df.columns if "uor" in c.lower() and "last" in c.lower()), None)
        if uor_col is None:
            uor_col = next((c for c in df.columns if "uor" in c.lower()), None)
        layer_col = next((c for c in df.columns if "layer" in c.lower()), None)
        if uor_col:
            u = pd.to_numeric(df[uor_col], errors="coerce").dropna()
            ge2 = int((u >= 2.0).sum())
            gt2 = int((u > 2.0).sum())
            omit_lb = float((1.0 - 1.0 / u).mean() * 100.0)
            print(f"  UOR col='{uor_col}': mean={u.mean():.4f} | >=2x: {ge2}/{len(u)} ({100*ge2/len(u):.2f}%) | >2x: {gt2}/{len(u)} ({100*gt2/len(u):.2f}%)")
            print(f"  Mean distinct-request omission LB (1 - 1/UOR): {omit_lb:.2f}%")
            if layer_col:
                per_layer = df.groupby(layer_col)[uor_col].agg(["mean", "std"]).reset_index()
                per_layer.to_csv(BASE / "layer_disagreement_profile.csv", index=False)
                print(f"  Saved layer_disagreement_profile.csv ({len(per_layer)} layers)")
                if plt is not None:
                    plt.figure(figsize=(7.0, 3.8))
                    plt.plot(per_layer[layer_col], per_layer["mean"], marker="o", linewidth=1.8, color="#1f4e79")
                    plt.fill_between(
                        per_layer[layer_col],
                        per_layer["mean"] - per_layer["std"],
                        per_layer["mean"] + per_layer["std"],
                        alpha=0.18,
                        color="#1f4e79",
                    )
                    plt.axhline(2.0, color="crimson", linestyle="--", linewidth=1.0, label="2.0x threshold")
                    plt.xlabel("Layer index (l)")
                    plt.ylabel(f"Mean {uor_col}")
                    plt.title("Layer-Wise Intra-Group UOR (Qwen2.5-7B, r=7)")
                    plt.legend(frameon=True)
                    plt.grid(alpha=0.25)
                    plt.tight_layout()
                    plt.savefig(BASE / "figure_layer_disagreement.png", dpi=300)
                    plt.close()
                    print("  Saved figure_layer_disagreement.png")
    else:
        print("  (pandas not installed; skipped layer-wise aggregation/plot)")
else:
    print(f"  MISSING: {gr_path}")

t32_path = SUPP / "timing-32160.json"
if t32_path.exists():
    tdata = json.loads(t32_path.read_text(encoding="utf-8"))
    if isinstance(tdata, dict):
        print(f"  timing-32160.json top keys: {list(tdata.keys())}")
        for k, v in list(tdata.items())[:3]:
            print(f"    {k}: type={type(v).__name__}, preview={str(v)[:180]}")
    elif isinstance(tdata, list):
        print(f"  timing-32160.json list len={len(tdata)}, item 0 keys={list(tdata[0].keys()) if isinstance(tdata[0], dict) else type(tdata[0]).__name__}")
        print(f"    item 0 preview: {str(tdata[0])[:220]}")
else:
    print(f"  MISSING: {t32_path}")

# Also check if qwen7b-prompt_rows.csv exists
pr_path = SUPP / "qwen7b-prompt_rows.csv"
if pr_path.exists():
    with pr_path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        prows = list(csv.reader(f))
    print(f"  qwen7b-prompt_rows.csv: {max(0, len(prows)-1)} rows | cols={prows[0] if prows else []}")


# ------------------------------------------------------------
# 4. MATH BOUNDARY TESTS + ANALYTICAL BREAK-EVEN MODEL
# ------------------------------------------------------------
print("\n============================================================")
print("[4] MATH BOUNDARY TESTS (Listing 1 Logic) & BREAK-EVEN MODEL")
print("============================================================")
# Test A: Forced partial tail at K=1 (T=34, B=16 => 3 pages: 16, 16, 2)
B, T, k_blocks = 16, 34, 1
n_blocks = math.ceil(T / B)
rem = T % B
probs = [0.10 / (T - 1)] * T
probs[0] = 0.90  # > 1/(K+1)=0.50 on page 0
mask = [False] * n_blocks
if rem > 0 and k_blocks == 1:
    mask[-1] = True  # exact Listing 1 branch
print(f"  Test A (K=1 forced partial tail, mass 0.90 on page 0): page0_kept={mask[0]}, tail_kept={mask[-1]}")

# Test B: Coordinatewise max on (1,0) and (0,1)
h1, h2 = [1.0, 0.0], [0.0, 1.0]
mx = [max(a, b) for a, b in zip(h1, h2)]
print(f"  Test B (Coordwise max on (1,0) & (0,1)): max={mx}, total_mass={sum(mx):.1f}")

# Test C: Valid simplex block-max vs block-mean example
p_sharp = [0.20] + [0.0] * 15
p_diff = [0.05] * 16
print(f"  Test C (Valid simplex): sum={sum(p_sharp)+sum(p_diff):.2f} | sharp(max={max(p_sharp):.2f}, mean={sum(p_sharp)/16:.4f}) vs diffuse(max={max(p_diff):.2f}, mean={sum(p_diff)/16:.4f})")

# Analytical break-even from Table 12 (Batch 4, 32,160 pos)
bs, tp_full, tp_pe, r_full, r_pe = 4, 5.575, 5.979, 212.34, 248.68
delta_prep = tp_pe - tp_full
delta_step = bs * (1.0 / r_full - 1.0 / r_pe)
h_star = delta_prep / delta_step
print(f"  Break-even (Table 12, Batch 4, 32,160 pos): delta_prep=+{delta_prep*1000:.1f} ms, gain={delta_step*1000:.3f} ms/step, H*={h_star:.1f} decode steps")

print("\nAudit complete!")
