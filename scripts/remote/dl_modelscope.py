# Download Qwen2.5-VL-3B-Instruct from ModelScope (fast from CN networks),
# resumable via Range requests, with per-file size verification.
import os
import sys
import time
import urllib.request

BASE = "https://modelscope.cn/models/Qwen/Qwen2.5-VL-3B-Instruct/resolve/master/"
DEST = "/root/cv/data/models/Qwen2.5-VL-3B-Instruct"
FILES = {
    "config.json": 1373,
    "generation_config.json": 216,
    "chat_template.json": 1050,
    "preprocessor_config.json": 350,
    "tokenizer.json": 7031645,
    "tokenizer_config.json": 5702,
    "vocab.json": 2776833,
    "merges.txt": 1671839,
    "model.safetensors.index.json": 65448,
    "model-00001-of-00002.safetensors": 3982649232,
    "model-00002-of-00002.safetensors": 3526688744,
}


def fetch(name, size):
    final = os.path.join(DEST, name)
    part = final + ".part"
    done = os.path.getsize(final) == size if os.path.exists(final) else False
    while not done:
        start = os.path.getsize(part) if os.path.exists(part) else 0
        if start >= size:
            os.rename(part, final)
            done = True
            break
        req = urllib.request.Request(BASE + name,
                                     headers={"Range": f"bytes={start}-"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r, \
                 open(part, "ab") as f:
                t0 = time.time()
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
        except Exception as e:
            print(f"{name}: retry after {type(e).__name__} "
                  f"at {os.path.getsize(part)/1e6:.0f}MB", flush=True)
            time.sleep(10)
        got = os.path.getsize(part) if os.path.exists(part) else 0
        dt = max(time.time() - t0, 0.1)
        print(f"{name}: {got/1e6:.0f}/{size/1e6:.0f}MB "
              f"{got/dt/1e6:.1f}MB/s", flush=True)
    print(f"{name}: OK", flush=True)


def main():
    os.makedirs(DEST, exist_ok=True)
    order = sorted(FILES, key=lambda n: FILES[n])
    for name in order:
        fetch(name, FILES[name])
    print("MODELSCOPE MODEL DONE", flush=True)


if __name__ == "__main__":
    main()
