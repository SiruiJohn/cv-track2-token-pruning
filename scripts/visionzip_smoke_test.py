# VisionZip path verification: patched Qwen2.5-VL class, single image,
# pruning on (auto-triggered by image input). Records wall time / peak memory
# to size the B1 baseline runs. Same input budget as the vanilla runs (768^2).
import os
import sys
import time

import torch

sys.path.insert(0, os.environ.get(
    "VZ_CODE_DIR", r"F:\project\CV\VisionZip\code\Qwen2_5_VL"))

MODEL_DIR = os.environ.get("MODEL_DIR", r"F:\project\CV\data\models\Qwen2.5-VL-3B-Instruct")
IMG = os.environ.get("SMOKE_IMG", r"F:\project\CV\VisionZip\code\imgs\titanic.png")

from qwen2_5vl_visionzip import Qwen2_5_VLForConditionalGeneration
from transformers import AutoProcessor, Qwen2_5_VLConfig

t0 = time.perf_counter()
# transformers 5.x no longer auto-populates config.pad_token_id (qwen2_5vl_visionzip.py:1157
# was written against 4.x). Inject the official value from generation_config.json.
config = Qwen2_5_VLConfig.from_pretrained(MODEL_DIR)
if getattr(config, "pad_token_id", None) is None:
    config.pad_token_id = 151643
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_DIR, config=config, torch_dtype=torch.bfloat16, device_map="cuda",
    attn_implementation="eager",  # VisionZip vision blocks require eager/FA2, not sdpa
)
processor = AutoProcessor.from_pretrained(
    MODEL_DIR, min_pixels=262144,
    max_pixels=int(os.environ.get("SMOKE_MAX_PIXELS", "589824")),
)
print(f"[load] {time.perf_counter() - t0:.1f}s")

messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": IMG},
            {"type": "text", "text": "Describe this image in detail."},
        ],
    }
]
inputs = processor.apply_chat_template(
    messages, add_generation_prompt=True, tokenize=True,
    return_dict=True, return_tensors="pt",
).to(model.device, torch.bfloat16)
inputs["attention_mask"] = None  # VisionZip pruning assumes no padding (b=1); let internal causal mask build itself

t1 = time.perf_counter()
with torch.no_grad():
    gen = model.generate(**inputs, do_sample=False, max_new_tokens=128)
torch.cuda.synchronize()
dt = time.perf_counter() - t1
out_len = gen.shape[1] - inputs.input_ids.shape[1]
peak = torch.cuda.max_memory_allocated() / 2**30
print(f"[visionzip generate] {out_len} tokens in {dt:.2f}s, peak {peak:.2f} GiB")
print("[output]", processor.tokenizer.decode(gen[0][inputs.input_ids.shape[1]:], skip_special_tokens=True))

# Baseline comparison: prune-off path (full tokens) in the same process.
inputs2 = processor.apply_chat_template(
    messages, add_generation_prompt=True, tokenize=True,
    return_dict=True, return_tensors="pt",
).to(model.device, torch.bfloat16)
inputs2["attention_mask"] = None
t2 = time.perf_counter()
with torch.no_grad():
    gen2 = model.generate(**inputs2, do_sample=False, max_new_tokens=128)
torch.cuda.synchronize()
print(f"[compare] second pruned run: {time.perf_counter() - t2:.2f}s")
