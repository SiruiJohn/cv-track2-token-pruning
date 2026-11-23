# Warm the HF datasets cache for the three benchmarks, with retries.
import time

from datasets import load_dataset

for attempt in range(60):
    try:
        for repo in ("echo840/OCRBench", "lmms-lab-encoder/MME",
                     "lmms-lab-encoder/ChartQA"):
            ds = load_dataset(repo, split="test")
            print(repo, len(ds), flush=True)
        print("WARM CACHE DONE", flush=True)
        break
    except Exception as e:
        print(f"attempt {attempt}: {type(e).__name__} {str(e)[:100]}", flush=True)
        time.sleep(30)
