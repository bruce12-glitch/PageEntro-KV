import json
import sys
import numpy as np
import pandas as pd

path = sys.argv[1]
with open(path, encoding="utf-8") as f:
    rows = [json.loads(line) for line in f if line.strip()]

df = pd.DataFrame(rows)
methods = sorted(df["method"].unique())
print(f"Loaded {len(df)} rows | tasks={df['subset'].nunique()} | methods={methods}\n")

print("=== Overall Macro Mean (0-100) ===")
for m in methods:
    g = df[df["method"] == m]
    tm = g.groupby("subset")["score"].mean()
    qasper = tm.get("qasper", float("nan"))
    ret = g["actual_retention"].mean() * 100.0 if "actual_retention" in g else float("nan")
    print(f"{m:14s} | macro_mean={tm.mean():6.2f} | qasper={qasper:6.2f} | ret={ret:5.2f}% | N={len(g)}")

print("\n=== Per-Task Mean Scores ===")
piv = df.pivot_table(index="subset", columns="method", values="score", aggfunc="mean")
print(piv.round(2).to_string())

if "raw_entrokv" in set(methods):
    raw = df[df["method"] == "raw_entrokv"].sort_values(["subset", "sample_id"]).reset_index(drop=True)
    print("\n=== Paired Within-Task Bootstrap (10,000 draws) ===")
    ci_results = {}
    for base_m in ["page_entrokv", "mean", "max", "full_kv"]:
        if base_m not in set(methods):
            continue
        base = df[df["method"] == base_m].sort_values(["subset", "sample_id"]).reset_index(drop=True)
        assert len(raw) == len(base), f"Row mismatch vs {base_m}: {len(raw)} vs {len(base)}"
        assert (raw["subset"].values == base["subset"].values).all(), f"Task mismatch vs {base_m}"
        assert (raw["sample_id"].values == base["sample_id"].values).all(), f"Sample ID mismatch vs {base_m}"
        assert (raw["input_hash"].values == base["input_hash"].values).all(), f"Input hash mismatch vs {base_m}"

        tasks = raw["subset"].unique()
        diffs = [
            raw.loc[raw["subset"] == t, "score"].to_numpy() - base.loc[base["subset"] == t, "score"].to_numpy()
            for t in tasks
        ]
        point = float(np.mean([d.mean() for d in diffs]))
        rng = np.random.default_rng(42)
        boots = np.array([
            np.mean([d[rng.integers(0, len(d), len(d))].mean() for d in diffs])
            for _ in range(10000)
        ])
        lo, hi = np.percentile(boots, [2.5, 97.5])
        ci_results[base_m] = (point, float(lo), float(hi))
        print(f"raw_entrokv - {base_m:12s} | diff={point:+6.2f} | 95% CI=[{lo:+6.2f}, {hi:+6.2f}]")

    beats_mean = "mean" in ci_results and ci_results["mean"][1] > 0.0
    beats_max = "max" in ci_results and ci_results["max"][1] > 0.0
    print("\n=== Gate Verdict ===")
    if beats_mean and beats_max:
        print("GO: raw_entrokv beats BOTH mean and max with 95% CI > 0. Proceed to 5%, 10%, 40%.")
    else:
        print("STOP: raw_entrokv does NOT beat both mean and max with 95% CI > 0. Save GPU credits and lock systems + negative-ablation framing.")