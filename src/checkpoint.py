import json
import os

class ResumableLogger:
    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.done = set()
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        r = json.loads(line)
                        self.done.add((r["model"], r["method"], r["budget"], r["subset"], r["sample_id"]))

    def is_done(self, model: str, method: str, budget: float, subset: str, sample_id: str) -> bool:
        return (model, method, budget, subset, sample_id) in self.done

    def log(self, record: dict):
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.done.add((record["model"], record["method"], record["budget"], record["subset"], record["sample_id"]))
