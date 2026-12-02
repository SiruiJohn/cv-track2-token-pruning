# Adaptive Visual Token Pruning for Vision-Language Models

A controlled empirical study of *where visual-token budget should go* in
Qwen2.5-VL-3B-Instruct: within one image (which tokens survive?) and across images
(which images deserve more tokens?), with matched random controls, offline replay of
saved outcomes, and a recovery probe. This repository holds the evaluation harness,
training/analysis scripts, per-item evaluation logs, and the final course report.

**Model**: Qwen2.5-VL-3B-Instruct · **Pruning**: patched VisionZip port
(`third_party/VisionZip/`) · **Benchmarks**: OCRBench (1,000), ChartQA (2,500), MME (2,374)

## Headline results

Full-test-set runs at nominal 70% retention; brackets are paired 95% bootstrap
intervals (VisionZip-70 minus matched random-70).

| Condition | OCRBench | ChartQA (%) | MME (official) |
|---|---:|---:|---:|
| Vanilla (100%) | 807 | 83.52 | 2231.58 |
| VisionZip-70 | 709 | 74.36 | 1997.75 |
| Random-70 (matched) | 664 | 71.52 | 1976.03 |
| VisionZip-50 | 665 | 70.72 | 1966.85 |
| Random-50 (matched, OCRBench only) | 615 | – | – |
| **VisionZip-70 − Random-70** | **+45 [25, 64]** | **+2.84 [1.56, 4.12]** | +21.72 [−32.45, 78.05] |

Sample-level budget routing: a Smart-Val head predicts resolution need at held-out
AUC **0.823 ± 0.046** vs **0.616 ± 0.060** for the best training-free signal on the
same splits; fixed-threshold routing beats fixed 70% pruning on OCRBench (+21 [4, 39])
and ChartQA (+3.36 [2.20, 4.56] pp) but transfers poorly to MME. At the *same estimated
aggregate token cost* as fixed VisionZip-70, a direct-gain router scores +10/+8/+18
correct items across three OCRBench holdouts, with only one interval excluding zero.
The likelihood-distilled token selector's historical advantage does not survive
corrected supervision (655 vs 709). Late-layer reinjection does not recover accuracy
(−21 [−38, −4] vs its same-runner null). See `report/main.pdf` for all protocols
and caveats. The report uses the CVPR 2026 two-column visual style only; it is not
prepared as a CVPR-compliant submission.

## Repository layout

```
scripts/                 evaluation, training, and analysis entry points
  eval_ocrbench.py       OCRBench harness (vanilla | visionzip), official scoring
  eval_bench.py          unified OCRBench / MME / ChartQA harness
  extract_features.py    frozen-feature extraction for sample-level routing
  train_budget_head*.py  P1: Smart-Val resolution-label heads (v1 exploratory, v2 unbiased eval)
  mine_necessity.py      P2 step 1: teacher-forced block-ablation necessity labels
  train_allocator.py     P2 step 2: token-level necessity-distilled scorer
  train_gain_head.py     gain-supervised routing head v3 (3-tier correctness, Hungarian)
  eval_gain_indomain*.py in-domain gain heads on ChartQA / OCRBench holdouts
  eval_fixed_threshold.py fixed vs transductive threshold routing (CPU replay)
  eval_token_cap_ocr.py  OCRBench replay at exact estimated aggregate token cost
  compose_eval.py        offline composition: route + reuse saved per-tier outcomes
  bootstrap_ci.py        paired bootstrap intervals over saved logs (v2 schema)
  make_figs.py           report figures (CPU, from eval_results/)
scripts/remote/          A800 orchestration (paramiko; endpoints via A800_HOST/A800_PORT, password via A800_PW)
third_party/VisionZip/   vendored patched VisionZip Qwen2.5-VL port (+ PATCHES.md, upstream Apache-2.0 LICENSE)
eval_results/            per-item logs (JSONL) and summaries (JSON) for every run
features/                per-item frozen-feature metadata (JSONL; tensors regenerable)
models/                  trained routing heads (budget_head.pt, allocator.pt)
report/                  final report (main.tex / main.pdf / figures; CVPR 2026 style files)
docs/                    project planning and setup notes
```

## Setup

```bash
conda create -y -n cvtz python=3.11
conda activate cvtz
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124  # GPU box
pip install -r requirements.txt
```

`environment.yml` is a full conda export of the local CPU analysis env
(numpy 2.4.6, torch 2.11.0+cu128, scipy 1.17.1); the GPU runs used
torch 2.6.0+cu124 with the same `transformers==4.49.0` pin (the VisionZip port
breaks on transformers 5.x — do not upgrade).

## Reproducing

CPU-only, from the committed logs (no GPU needed):

```bash
python scripts/bootstrap_ci.py                 # paired bootstrap intervals (schema v2)
python scripts/eval_token_cap_ocr.py --self-test
python scripts/eval_token_cap_ocr.py           # exact-cost OCRBench replay -> eval_results/token_cap_ocr/
python scripts/replay_local.py                 # composed latency + disjoint-fold / MME image-lock replay
python scripts/make_figs.py                    # regenerate report figures
```

Rebuild the report (any TeX Live with BibTeX; the CVPR 2026 style files are vendored
in `report/`, see `report/TEMPLATE_SOURCE.md`):

```bash
cd report && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

GPU runs (single A800, bf16, greedy, `max_pixels=1048576`):

```bash
python scripts/eval_ocrbench.py --model vanilla --max-pixels 1048576 --out eval_results/a800/vanilla/preds.jsonl
python scripts/eval_ocrbench.py --model visionzip --dominant 0.65 --max-pixels 1048576 \
    --out eval_results/a800/vz70/preds.jsonl        # VZ_CODE_DIR must point at third_party/VisionZip
```

`VZ_MODE=attn|random|fused|rel|learned` and `VZ_DOMINANT`/`VZ_CONTEXTUAL` switch the
selection strategy inside the patched port (see `third_party/VisionZip/PATCHES.md`).

### Data and model downloads (not included in this repo)

- **Qwen2.5-VL-3B-Instruct** weights — Hugging Face or ModelScope; subject to the
  Qwen license (research use). Not redistributed here.
- **OCRBench** `echo840/OCRBench`, **ChartQA** `HuggingFaceM4/ChartQA`, **MME**
  `lmms-lab/MME`, **VisionThink-Smart-Val** — standard HF dataset IDs; lmms-eval
  fetches them automatically.
- **Regenerable artifacts** excluded for size: `features/*.pt` (rebuild with
  `scripts/extract_features.py`), `eval_results/**/*.pt` routing-head checkpoints
  (rebuild with `scripts/train_gain_head.py` / `eval_gain_indomain*.py`), and
  `necessity/` labels (rebuild with `scripts/mine_necessity.py`; ~5 min on an A800).

The CPU scripts assert row counts, identity fields, and input hashes from
`eval_results/` before any analysis, so a fresh clone reproduces the committed
numbers exactly (routing replays are byte-for-byte deterministic).

## License

Project code: MIT (see `LICENSE`). `third_party/VisionZip/` contains code from
[VisionZip](https://github.com/dvlab-research/VisionZip) (Apache License 2.0,
included); modifications are listed in `PATCHES.md`. Benchmark datasets and model
weights keep their own licenses. Generative AI assistance was used for
implementation, statistical checking, and language editing; all results are
reproducible from the committed logs.
