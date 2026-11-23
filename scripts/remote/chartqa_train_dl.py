# Download the ChartQA official train shards (images embedded) for the
# in-domain gain-head experiment. Resumable; retries transient hub errors.
import os
import time

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
from huggingface_hub import snapshot_download

LOCAL = "/root/cv/data/chartqa_train"
for attempt in range(60):
    try:
        path = snapshot_download("HuggingFaceM4/ChartQA", repo_type="dataset",
                                 allow_patterns=["data/train-*"], local_dir=LOCAL,
                                 max_workers=4)
        print("DOWNLOAD_DONE", path, flush=True)
        break
    except Exception as exc:
        print(f"attempt {attempt}: {type(exc).__name__} {str(exc)[:160]}", flush=True)
        time.sleep(20)
else:
    print("DOWNLOAD_FAILED", flush=True)
