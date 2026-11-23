# Fixed seeded selection of ChartQA-train dev/eval samples for the gain-head
# experiment. Writes ONE combined parquet consumed by both eval_bench.py and
# extract_features.py via BENCH_DATA_DIR (rows 0..999 dev, 1000..1799 eval),
# plus a manifest with per-row identities for later verification.
import glob
import hashlib
import json
import os
import re

import numpy as np
from datasets import Dataset, Features, Image as HFImage, Value, load_dataset

LOCAL = "/root/cv/data/chartqa_train/data"
OUT = "/root/cv/data/datasets/ChartQA/data"
N_DEV, N_EVAL, SEED = 1000, 800, 20261122

shards = sorted(glob.glob(f"{LOCAL}/train-*.parquet"),
                key=lambda f: int(re.search(r"train-(\d+)-of-", f).group(1)))
assert len(shards) == 3, shards
ds = load_dataset("parquet", data_files=shards, split="train")
n = len(ds)
print(f"train rows: {n} columns: {ds.column_names}", flush=True)

rng = np.random.default_rng(SEED)
perm = rng.permutation(n)
roles = ([("dev", int(i)) for i in sorted(perm[:N_DEV])]
         + [("eval", int(i)) for i in sorted(perm[N_DEV:N_DEV + N_EVAL])])

def doc_fields(doc):
    q = doc["query"] if "query" in ds.column_names else doc["question"]
    label = doc["label"] if "label" in ds.column_names else doc["answer"]
    variants = [str(a) for a in (label if isinstance(label, list) else [label])]
    hm = doc.get("human_or_machine")
    typ = ({"0": "human", "1": "machine"}.get(str(hm))
           if hm is not None else None) or doc.get("type") or "chartqa_train"
    return q, variants[0], variants, str(typ)

rows, manifest_rows = [], []
for parquet_idx, (role, src_idx) in enumerate(roles):
    doc = ds[src_idx]
    q, ans_used, variants, typ = doc_fields(doc)
    rows.append({"question": q, "answer": ans_used, "answers_all": variants,
                 "type": typ, "row_id": src_idx, "role": role,
                 "image": doc["image"].convert("RGB")})
    manifest_rows.append({
        "parquet_idx": parquet_idx, "row_id": src_idx, "role": role, "type": typ,
        "question": q, "answer_used": ans_used, "answers_all": variants,
        "identity_sha": hashlib.sha256(json.dumps([q, ans_used], ensure_ascii=False)
                                       .encode("utf-8")).hexdigest(),
    })

feat = Features({"question": Value("string"), "answer": Value("string"),
                 "answers_all": [Value("string")], "type": Value("string"),
                 "row_id": Value("int64"), "role": Value("string"),
                 "image": HFImage()})
os.makedirs(OUT, exist_ok=True)
parquet_path = f"{OUT}/dev_eval_{len(rows)}.parquet"
Dataset.from_list(rows, features=feat).to_parquet(parquet_path)

manifest = {"source": "HuggingFaceM4/ChartQA#train", "seed": SEED,
            "n_dev": N_DEV, "n_eval": N_EVAL,
            "parquet": os.path.basename(parquet_path),
            "rows": manifest_rows}
with open(f"{OUT}/manifest.json", "w", encoding="utf-8") as stream:
    json.dump(manifest, stream, ensure_ascii=False)

# verify round-trip: reload, decode images, check roles and identities
back = load_dataset("parquet", data_files=[parquet_path], split="train")
assert len(back) == N_DEV + N_EVAL
assert [back[i]["role"] for i in range(5)] == ["dev"] * 5
assert back[N_DEV]["role"] == "eval"
img = back[0]["image"]
assert img.mode == "RGB" and min(img.size) > 0
for probe in (0, N_DEV // 2, N_DEV, len(back) - 1):
    row, man = back[probe], manifest_rows[probe]
    got = hashlib.sha256(json.dumps([row["question"], row["answer"]],
                                    ensure_ascii=False).encode("utf-8")).hexdigest()
    assert got == man["identity_sha"], probe
print(f"SELECT_DONE n={len(back)} parquet={parquet_path}", flush=True)
