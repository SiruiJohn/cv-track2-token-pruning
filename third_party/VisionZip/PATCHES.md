# Patches to upstream VisionZip (Qwen2.5-VL port)

Upstream: <https://github.com/dvlab-research/VisionZip> (Apache License 2.0, see
`LICENSE`). This directory vendors a single file, `qwen2_5vl_visionzip.py`, a
standalone model-class module (it imports only `torch` and `transformers`, not the
upstream `visionzip` package). All experimental branches are switched by environment
variables and default to upstream behavior.

## Why patched

1. Upstream bug: after selecting dominant tokens, the pruned
   `inputs_embeds`/`position_ids` were not accompanied by a trimmed `cache_position`,
   which crashes prefill on the pinned transformers version (4.49.0). The forward
   now trims `cache_position` consistently with the selected sequence.
2. Research instrumentation: fixed-ratio pruning cannot answer allocation questions
   by itself, so selection is parameterized for controlled comparisons (below).

## Environment-variable switches (defaults reproduce upstream behavior)

| Variable | Purpose |
|---|---|
| `VZ_DOMINANT`, `VZ_CONTEXTUAL` | dominant/contextual retention ratios (0.65/0.05 for nominal 70%, 0.45/0.05 for 50%) |
| `VZ_PASSTHROUGH` | `1` skips the prune and keeps every visual token (fixed-threshold tier 100). Unset reproduces upstream pruning |
| `VZ_MODE` | `attn` (upstream), `random` (seeded random dominant selection, matched-count control), `fused` (attention x relevance^alpha), `rel` (pure relevance), `learned` (token scorer head) |
| `VZ_SEED` | seed for the `random` mode permutation |
| `VZ_ALPHA` | exponent for the `fused` mode |
| `VZ_HEAD` | checkpoint path for the `learned` mode token scorer |
| `VZ_RECOVERY` | contextual-slot content policy: `uniform` (upstream merge), `null` (anchors keep own content, dropped contributions removed), variants for recovery ablations |
| `VZ_R1B`, `VZ_R1B_LAYERS`, `VZ_R1B_SCALE` | R1b: inject pooled mean-removed dropped-token features into existing anchor rows over a fraction of late decoder layers (no new slots) |
| `VZ_LOG_BUDGET` | emit per-sample retained-token counts and checksums (budget-identity audit trail) |

## Not included here

Paper PDFs, demo media, and the upstream package sources are omitted to keep the
repository lean; see the upstream repo for the full fork. The report
(`report/main.tex`) describes the experiments these switches support.
