# Warm the three benchmark datasets into the remote HF cache (retrying each
# repo; hf_hub_download resumes partial files, so a broken mirror connection
# costs one attempt, not the file). Row counts verify success.
import os
import time

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from datasets import load_dataset

for repo, split in [("echo840/OCRBench", "test"),
                    ("lmms-lab-encoder/MME", "test"),
                    ("lmms-lab-encoder/ChartQA", "test")]:
    for attempt in range(1, 13):
        try:
            ds = load_dataset(repo, split=split)
            print(f"WARMED {repo} rows={len(ds)} cols={ds.column_names}", flush=True)
            break
        except Exception as exc:
            print(f"ATTEMPT {attempt} {repo}: {type(exc).__name__} {str(exc)[:160]}", flush=True)
            time.sleep(15)
    else:
        print(f"WARM_FAILED {repo}", flush=True)
print("WARM_CAP_DONE", flush=True)
