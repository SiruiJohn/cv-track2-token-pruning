# W1 smoke test: vanilla Qwen2.5-VL-3B single-sample generation with timing.
# Config per PROJECT_PLAN.md §9.2: bf16, max_pixels=1024*1024, min_pixels=512*512, batch_size=1.
import sys
import time

import torch

MODEL_DIR = r"F:\project\CV\data\models\Qwen2.5-VL-3B-Instruct"
IMG = sys.argv[1] if len(sys.argv) > 1 else r"F:\project\CV\VisionZip\code\imgs\demo_1.png"

t0 = time.perf_counter()
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_DIR,
    torch_dtype=torch.bfloat16,
    device_map="cuda",
    attn_implementation="eager",  # VisionZip path needs eager attention for attn_logits
)
processor = AutoProcessor.from_pretrained(
    MODEL_DIR,
    min_pixels=512 * 512,
    max_pixels=1024 * 1024,
)
print(f"[load] model+processor: {time.perf_counter() - t0:.1f}s")
print(f"[gpu] allocated {torch.cuda.memory_allocated() / 2**30:.2f} GiB, "
      f"reserved {torch.cuda.memory_reserved() / 2**30:.2f} GiB")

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

n_img_tokens = int((inputs.input_ids == model.config.image_token_id).sum())
print(f"[input] total prompt tokens: {inputs.input_ids.shape[1]}, visual tokens: {n_img_tokens}")

# Prefill timing (single forward, no generation)
torch.cuda.synchronize()
t1 = time.perf_counter()
with torch.no_grad():
    logits = model(**inputs).logits[:, -1:, :]
torch.cuda.synchronize()
prefill = time.perf_counter() - t1
print(f"[prefill] {prefill:.2f}s for {inputs.input_ids.shape[1]} tokens")

t2 = time.perf_counter()
with torch.no_grad():
    gen = model.generate(
        **inputs, do_sample=False, max_new_tokens=128,
        repetition_penalty=1.0,
    )
torch.cuda.synchronize()
gen_time = time.perf_counter() - t2
out_len = gen.shape[1] - inputs.input_ids.shape[1]
peak = torch.cuda.max_memory_allocated() / 2**30
print(f"[generate] {out_len} new tokens in {gen_time:.2f}s "
      f"({out_len / gen_time:.1f} tok/s), prefill included")
print(f"[timing summary] prefill={prefill:.2f}s  e2e_128tok={gen_time:.2f}s")
print(f"[gpu peak] {peak:.2f} GiB")
print("[output]", processor.tokenizer.decode(gen[0][inputs.input_ids.shape[1]:], skip_special_tokens=True))
