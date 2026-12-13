#!/usr/bin/env python3
# Prefer ModelScope for benchmark assets; fall back to hf-mirror only when the
# dataset is not mirrored on ModelScope (OCRBench, VisionThink-Smart-Val).
# Range-resumable; skips files that already match the expected size.
import os
import time
import urllib.request

UA = "Mozilla/5.0"
ROOT = "/root/cv/data"

# (label, dest_path, url, expected_size_bytes)
JOBS = [
    # MME test shards (ModelScope)
    ("MME", f"{ROOT}/datasets/MME/data/test-00000-of-00004-a25dbe3b44c4fda6.parquet",
     "https://modelscope.cn/datasets/lmms-lab/MME/resolve/master/data/test-00000-of-00004-a25dbe3b44c4fda6.parquet",
     34854593),
    ("MME", f"{ROOT}/datasets/MME/data/test-00001-of-00004-7d22c7f1aba6fca4.parquet",
     "https://modelscope.cn/datasets/lmms-lab/MME/resolve/master/data/test-00001-of-00004-7d22c7f1aba6fca4.parquet",
     109541429),
    ("MME", f"{ROOT}/datasets/MME/data/test-00002-of-00004-594798fd3f5b029c.parquet",
     "https://modelscope.cn/datasets/lmms-lab/MME/resolve/master/data/test-00002-of-00004-594798fd3f5b029c.parquet",
     694888210),
    ("MME", f"{ROOT}/datasets/MME/data/test-00003-of-00004-53ae1794f93b1e35.parquet",
     "https://modelscope.cn/datasets/lmms-lab/MME/resolve/master/data/test-00003-of-00004-53ae1794f93b1e35.parquet",
     24734047),
    # ChartQA test (ModelScope; train shards covered by chartqa_ms_dl.py)
    ("ChartQA", f"{ROOT}/datasets/ChartQA/data/test-00000-of-00001-e2cd0b7a0f9eb20d.parquet",
     "https://modelscope.cn/datasets/HuggingFaceM4/ChartQA/resolve/master/data/test-00000-of-00001-e2cd0b7a0f9eb20d.parquet",
     68898419),
    ("ChartQA", f"{ROOT}/datasets/ChartQA/data/val-00000-of-00001-0f11003c77497969.parquet",
     "https://modelscope.cn/datasets/HuggingFaceM4/ChartQA/resolve/master/data/val-00000-of-00001-0f11003c77497969.parquet",
     50225558),
    # OCRBench — not on ModelScope; CN HF mirror
    ("OCRBench", f"{ROOT}/datasets/OCRBench/data/test-00000-of-00001.parquet",
     "https://hf-mirror.com/datasets/echo840/OCRBench/resolve/main/data/test-00000-of-00001.parquet",
     67576988),
    # Smart-Val arrow layout for load_from_disk — not on ModelScope; CN HF mirror
    ("Smart-Val", f"{ROOT}/datasets/VisionThink-Smart-Val/data-00000-of-00001.arrow",
     "https://hf-mirror.com/datasets/Senqiao/VisionThink-Smart-Val/resolve/main/data-00000-of-00001.arrow",
     276039728),
    ("Smart-Val", f"{ROOT}/datasets/VisionThink-Smart-Val/dataset_info.json",
     "https://hf-mirror.com/datasets/Senqiao/VisionThink-Smart-Val/resolve/main/dataset_info.json",
     851),
    ("Smart-Val", f"{ROOT}/datasets/VisionThink-Smart-Val/state.json",
     "https://hf-mirror.com/datasets/Senqiao/VisionThink-Smart-Val/resolve/main/state.json",
     360),
]


def fetch(dest, url, size, label):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest) and os.path.getsize(dest) == size:
        print(f"{label} SKIP {dest} ({size})", flush=True)
        return True
    part = dest + ".part"
    # reuse partial if present
    if os.path.exists(dest) and os.path.getsize(dest) != size:
        # incomplete final file — treat as part
        os.rename(dest, part)
    attempts = 0
    while True:
        have = os.path.getsize(part) if os.path.exists(part) else 0
        if have >= size:
            os.rename(part, dest)
            print(f"{label} OK {dest}", flush=True)
            return True
        if attempts >= 60:
            print(f"{label} FAIL {dest} at {have}/{size}", flush=True)
            return False
        attempts += 1
        headers = {"User-Agent": UA}
        if have:
            headers["Range"] = f"bytes={have}-"
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=60) as r, open(part, "ab" if have else "wb") as f:
                if have and getattr(r, "status", 200) not in (200, 206):
                    raise RuntimeError(f"bad resume status {r.status}")
                t0 = time.time()
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            got = os.path.getsize(part) if os.path.exists(part) else 0
            dt = max(time.time() - t0, 0.1)
            print(f"{label} {got/1e6:.1f}/{size/1e6:.1f}MB "
                  f"{(got-have)/dt/1e6:.1f}MB/s attempt={attempts}", flush=True)
        except Exception as e:
            print(f"{label} retry {attempts}: {type(e).__name__} {str(e)[:120]} "
                  f"at {have/1e6:.1f}MB", flush=True)
            time.sleep(10)


def main():
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    ok = True
    for label, dest, url, size in JOBS:
        if not fetch(dest, url, size, label):
            ok = False
    print("DATASETS_MS_DONE" if ok else "DATASETS_MS_FAILED", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
