#!/usr/bin/env bash
set -euo pipefail

WORKDIR="${WORKDIR:?Set WORKDIR to your scratch folder}"
export HF_HOME="$WORKDIR/hf_cache"
export TORCH_HOME="$WORKDIR/torch_cache"
export TRITON_CACHE_DIR="$WORKDIR/triton_cache"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export WANDB_MODE=disabled
export VLLM_NO_USAGE_STATS=1
export DO_NOT_TRACK=1

MODEL="${1:-meta-llama/Llama-3.1-8B-Instruct}"
TAG="${2:-llama3_8b}"
OUT="$WORKDIR/results/$TAG"
mkdir -p "$OUT"

echo "[Run] LongBench 4-GPU sharded: $MODEL"
CUDA_VISIBLE_DEVICES=0 python runners/run_longbench.py --model "$MODEL" --dtype bfloat16 --tasks narrativeqa,qasper,multifieldqa_en,hotpotqa --out "$OUT/lb_shard0.jsonl" &
CUDA_VISIBLE_DEVICES=1 python runners/run_longbench.py --model "$MODEL" --dtype bfloat16 --tasks 2wikimqa,musique,gov_report,qmsum --out "$OUT/lb_shard1.jsonl" &
CUDA_VISIBLE_DEVICES=2 python runners/run_longbench.py --model "$MODEL" --dtype bfloat16 --tasks multi_news,trec,triviaqa,samsum --out "$OUT/lb_shard2.jsonl" &
CUDA_VISIBLE_DEVICES=3 python runners/run_longbench.py --model "$MODEL" --dtype bfloat16 --tasks passage_count,passage_retrieval_en,lcc,repobench-p --out "$OUT/lb_shard3.jsonl" &
wait

cat "$OUT"/lb_shard*.jsonl > "$OUT/longbench_merged.jsonl"
python scripts/summarize_results.py --input "$OUT/longbench_merged.jsonl" --out "$OUT/longbench_summary.csv"
echo "[Done] Summary saved to $OUT/longbench_summary.csv"