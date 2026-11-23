# Download the three ChartQA train shards from the ModelScope mirror of
# HuggingFaceM4/ChartQA (identical file names/sizes to the HF repo).
# Range-resumable; verifies 206 before appending to a partial file.
import os
import time
import urllib.request

BASE = "https://modelscope.cn/datasets/HuggingFaceM4/ChartQA/resolve/master/"
FILES = [
    ("data/train-00000-of-00003-49492f364babfa44.parquet", 219024215),
    ("data/train-00001-of-00003-7302bae5e425bbc7.parquet", 310674206),
    ("data/train-00002-of-00003-194c9400785577a2.parquet", 315273201),
]
LOCAL = "/root/cv/data/chartqa_train"

ok = True
for rel, total in FILES:
    dest = os.path.join(LOCAL, rel)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    attempts = 0
    while True:
        have = os.path.getsize(dest) if os.path.exists(dest) else 0
        if have >= total:
            break
        if attempts >= 40:
            print(f"{rel} FAILED after {attempts} attempts at {have}/{total}", flush=True)
            ok = False
            break
        attempts += 1
        req = urllib.request.Request(BASE + rel, headers={"User-Agent": "Mozilla/5.0",
                                                          "Range": f"bytes={have}-"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                if have and r.status != 206:
                    raise RuntimeError(f"expected 206 on resume, got {r.status}")
                with open(dest, "ab" if have else "wb") as stream:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        stream.write(chunk)
            print(f"{rel}: {os.path.getsize(dest)}/{total}", flush=True)
        except Exception as exc:
            print(f"{rel} attempt {attempts}: {type(exc).__name__} {str(exc)[:120]}", flush=True)
            time.sleep(10)
    if os.path.exists(dest) and os.path.getsize(dest) == total:
        print(f"{rel} COMPLETE", flush=True)

if ok and all(os.path.getsize(os.path.join(LOCAL, rel)) == total for rel, total in FILES):
    print("MS_DL_DONE", flush=True)
else:
    print("MS_DL_FAILED", flush=True)
