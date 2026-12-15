import os
from huggingface_hub import snapshot_download
from datasets import load_dataset

MODELS = [
    "meta-llama/Llama-3.1-8B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct",
    "google/gemma-2-9b-it",
]

LONGBENCH_EN = [
    "narrativeqa", "qasper", "multifieldqa_en", "hotpotqa", "2wikimqa",
    "musique", "gov_report", "qmsum", "multi_news", "trec", "triviaqa",
    "samsum", "passage_count", "passage_retrieval_en", "lcc", "repobench-p",
]

def main():
    token = os.environ.get("HF_TOKEN")
    for repo in MODELS:
        print(f"Downloading model: {repo}")
        snapshot_download(repo_id=repo, token=token, ignore_patterns=["original/*"])

    for subset in LONGBENCH_EN:
        print(f"Downloading LongBench/{subset}")
        load_dataset("THUDM/LongBench", subset, split="test", trust_remote_code=True)

    print("ALL ASSETS CACHED IN:", os.environ.get("HF_HOME"))

if __name__ == "__main__":
    main()
