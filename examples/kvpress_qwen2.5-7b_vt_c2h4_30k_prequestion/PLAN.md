# Pre-registration: SnapKV with compression before the question, Qwen2.5-7B-Instruct, vt_c2h4 at 30K

Written 2026-12-02, before any treatment arm of this campaign ran. This is a new campaign, with its own plan, under
decodecert's rule that no treatment is added to a campaign after a verdict has been seen. Two timestamp proofs of this
file as committed sit beside it: `PLAN.md.tsr`, an RFC 3161 reply from a public timestamp authority, and `PLAN.md.ots`,
an OpenTimestamps proof anchored in the Bitcoin blockchain. Both were obtained before the first treatment run and both
verify this file byte for byte, so this text was not changed afterward.

## Question

The campaign in `examples/kvpress_qwen2.5-7b_vt_c2h4_30k/` found SnapKV non-inferior at 50% and at 90% eviction. SnapKV
keeps the KV entries that the last 64 prompt tokens attended to, and in RULER's layout those tokens are the question.
The method therefore chose what to keep with the question in view. This campaign asks whether the two verdicts hold
when the cache is compressed before the question is appended, which is how a cache would be compressed in a
multi-turn or question-later setting.

## Arms

| arm | setting |
|---|---|
| control = anchor | the three control runs of the earlier campaign, reused: transformers 5.2.0, PyTorch 2.11.0, bf16, no press, base prompt format (`--no-anchor`, transformers serves no 8-bit KV cache) |
| treatment 1 | kvpress 0.5.5 `SnapKVPress(compression_ratio=0.5)`, compressing the prompt up to the last `\nQuestion:` only, then the question and answer prefix fed uncompressed (`--question-marker`) |
| treatment 2 | the same with `SnapKVPress(compression_ratio=0.9)` |

The prompts are byte-identical to the earlier campaign's, so the items pair with the reused control runs. Only what
the press sees when it chooses what to keep differs.

## Judge settings

| setting | value |
|---|---|
| margin delta | 0.05 on the fractional score, with the all-correct rate reported |
| band | anchor accuracy 90% interval inside [0.60, 0.90], already known in band (0.676 at 100 items, 0.678 at 500) |
| items per task | 500 |
| bounds | BCa, 10,000 resamples, 5 seeds, one-sided 0.025 each |
| runs per arm | R = 3 for each treatment, the engine being non-deterministic (shown in the earlier campaign) |
| metric | all (fraction of answers found) |
| required pattern | `^(vt(_\|$)\|cwe\|fwe)`, satisfied by vt_c2h4 |
| arm identity | `--arm-kv control=hf:bfloat16`, `--arm-kv treatment@SnapKV-prequestion@0.5=kvpress:SnapKVPress@0.5`, `--arm-kv treatment@SnapKV-prequestion@0.9=kvpress:SnapKVPress@0.9`, `--expect-layers 28` |
| determinism record | run 1 of each treatment carries a 60-item fresh-process check, for the record. The verdict uses R = 3 regardless |

## Tasks

vt_c2h4 at N = 30720 only, the cell the earlier campaign certified on. No other task is run in this campaign.

## Stopping rule

Both treatments are run to completion and judged in one call. Nothing is added or removed after the verdicts are
seen. Whatever they are, they are published in this directory with the arms compacted.

## What is expected

No expectation is recorded. The earlier campaign's guess for SnapKV at 0.9 was wrong, and the question here is open.
