import argparse
import pandas as pd

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    df = pd.read_json(args.input, lines=True)
    summary = (
        df.groupby(["model", "method", "budget", "subset"], as_index=False)
        .agg(mean_score=("score", "mean"), count=("score", "count"), mean_latency_s=("latency_s", "mean"))
    )
    summary.to_csv(args.out, index=False)
    print(summary.to_string(index=False))

if __name__ == "__main__":
    main()
