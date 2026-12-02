# Dump the cached MME dataset to the offline BENCH_DATA_DIR parquet layout,
# so eval_bench never touches the network for MME again.
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

from datasets import load_dataset

ds = load_dataset("lmms-lab-encoder/MME", split="test")
out = "/root/cv/data/datasets/MME/data"
os.makedirs(out, exist_ok=True)
path = f"{out}/test-00000-of-00001.parquet"
ds.to_parquet(path)
back = load_dataset("parquet", data_files=[path], split="train")
assert len(back) == len(ds) == 2374, (len(back), len(ds))
print(f"MME_DUMP_OK rows={len(back)} cols={back.column_names} -> {path}", flush=True)
