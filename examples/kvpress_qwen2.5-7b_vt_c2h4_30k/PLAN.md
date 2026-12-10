# Pre-registration: SnapKV (kvpress) on Qwen2.5-7B-Instruct

Written 2026-12-01, before any treatment arm of the campaign ran. Nothing below changes after a result is seen; the
verdict is published whatever it is. See `docs/WALKTHROUGH.md` for the procedure.

## Arms

| arm | engine | setting |
|---|---|---|
| treatment | transformers 5.2.0, PyTorch 2.11.0 (cu128), SDPA attention, bf16 | kvpress 0.5.5 `SnapKVPress(compression_ratio=0.5)` (window 64, kernel 5, defaults) |
| control | same engine, no press | bf16 KV cache |
| anchor | none exists: transformers serves no 8-bit KV cache | the control is the anchor (`--no-anchor`) |

Model `Qwen/Qwen2.5-7B-Instruct` (snapshot a09a3545), base-format RULER prompts with RULER's `answer_prefix`
appended, greedy decoding, batch 1, one NVIDIA GH200.

## Judge settings

| setting | value |
|---|---|
| margin delta | 0.05 (five accuracy points) |
| power band | anchor accuracy 90% interval inside [0.60, 0.90] |
| items per task | 500 |
| bootstrap | BCa, 10,000 resamples, 5 seeds |
| runs per arm | R = 3, two-stage (item x run) bootstrap |
| required pattern | `^vt(_|$)` (RULER variable tracking) |
| arm identity | `--arm-kv treatment=kvpress:SnapKVPress@0.5 --arm-kv control=hf:bfloat16 --expect-layers 28` |

## Why R = 3

The engine is not deterministic run to run. On a 12-item probe of the control arm at 30K context, 11 items
reproduced and one changed two of five answers; requesting deterministic PyTorch kernels did not close the gap.
A single run per arm therefore has no estimand (PROTOCOL.md §8), and the two-stage bootstrap with R >= 2 is
required. R = 3 was chosen before the campaign.

## Context length and tasks: the dense-only sweep

Rule, fixed in advance: certify every task that is powered at the **largest tested length where the control sits
in the band**; run no task the sweep shows saturated or floored. The control arm alone decides; no treatment ran
during the sweep. n = 100 per cell.

| task | N = 8192 | N = 16384 | N = 30720 |
|---|---|---|---|
| vt_c2h4 | 0.734 [0.700, 0.767] in band | 0.704 [0.671, 0.738] in band | 0.676 [0.643, 0.708] **in band** |
| vt_c4h4 | 0.576 [0.540, 0.612] band-edge | 0.556 [0.520, 0.592] floor | 0.50 (20 items, smoke) floor |
| niah_multikey_2 | not run | 1.000 saturated | 0.980 [0.953, 1.000] saturated |

Chosen: **vt_c2h4 at N = 30720**, the only powered cell at the largest length. The needle task is saturated for
this model at every length tried and would be informative only, so it is not run; vt_c4h4 is on the floor.

## What will be published

The three runs of each arm, compacted (prompts hashed), the judge's output and JSON, and this plan, under
`examples/kvpress_qwen2.5-7b/`, with whatever verdict results.

## Addendum, 2026-12-01, after the SnapKV@0.5 verdict: two more treatment arms

Written after the first verdict was seen and before either new arm ran. Everything else above is unchanged: same
model, data file, length, task, items, judge settings, control runs (the three existing control runs are reused as
the anchor), and R = 3.

| arm | press | why |
|---|---|---|
| treatment 2 | kvpress `StreamingLLMPress(compression_ratio=0.5)` | content-blind eviction (attention sinks plus a recent window) at the same ratio as SnapKV; the expectation, stated here in advance, is a failing verdict on a multi-hop task |
| treatment 3 | kvpress `SnapKVPress(compression_ratio=0.9)` | the same method at a harsher ratio; the expectation is UNRESOLVED or INFERIOR, and this is written down as a guess, not a result |

Both verdicts are published whatever they are. Arm identity: `--arm-kv treatment=kvpress:<Press>@<ratio>` per arm,
`--expect-layers 28`.

## Note added 2026-12-02

Three names in the text above changed after it was written and logged. The text is left as it was.
`docs/WALKTHROUGH.md` was merged into this directory's `README.md`. The rule for runs is now section 9 of
`docs/PROTOCOL.md`, not section 8. This directory is `examples/kvpress_qwen2.5-7b_vt_c2h4_30k/`.
