# kvpress on Qwen2.5-7B-Instruct, vt_c2h4 at 30K, compressed with the question in the prompt

Three KV-cache compression settings from NVIDIA [kvpress](https://github.com/NVIDIA/kvpress) 0.5.5, judged against
one control, following the seven steps in the README. In every treatment here the whole prompt, question included, was
prefilled and then compressed, which is how kvpress's own pipeline applies a press. The companion campaign
[`../kvpress_qwen2.5-7b_vt_c2h4_30k_prequestion/`](../kvpress_qwen2.5-7b_vt_c2h4_30k_prequestion/) compresses before
the question, and its verdicts differ, so the timing is part of what is certified here. The engine is Hugging Face transformers 5.2 with PyTorch 2.11,
bf16, on one NVIDIA GH200, with RULER's base prompt format. The arms were produced with `contrib/hf_arm.py`.

| treatment | KV kept | accuracy | bounds (one-sided 0.025 each) | all-correct rate | verdict |
|---|---|---|---|---|---|
| `SnapKVPress(0.5)`, compressed with the question | 0.500 | 0.681 | [-0.003, +0.009] | 0.110 | NON-INFERIOR, CERTIFIABLE |
| `StreamingLLMPress(0.5)`, compressed with the question | 0.500 | 0.429 | [-0.273, -0.224] | 0.048 | INFERIOR, FAILS |
| `SnapKVPress(0.9)`, compressed with the question | 0.100 | 0.669 | [-0.022, +0.004] | 0.092 | NON-INFERIOR, CERTIFIABLE |

Control accuracy 0.678, all-correct rate 0.094. Task vt_c2h4 at N = 30720, 500 items, three runs per arm.

Two things about this campaign should be read before the table. It was run before the protocol forbade adding
treatments after a verdict (protocol section 10), and its second and third treatments were added by a dated addendum
after the first verdict. Under the current protocol they would be a separate campaign with their own plan. And each
vt_c2h4 item has five answers, so the score counts answers: the all-correct rates show that no arm, the control
included, gets all five on more than one item in nine.

Files in this directory:

- `PLAN.md`: the pre-registration, written before each treatment ran. A dated note at the end records file names that
  changed after it was written.
- `control/`, `snapkv_0.5/`, `streamingllm_0.5/`, `snapkv_0.9/`: three runs each. Prompts are replaced by their
  SHA-256, and `contrib/check_prompts.py` confirms regenerated RULER prompts against them.
- `judge.log`, `verdict.json`: the judge's output.

## 1. The arms

- **Treatment:** `SnapKVPress(compression_ratio=0.5)`. After prefill it evicts half of the prompt's KV entries, keeping
  those the last 64 prompt tokens attended to most. In RULER's layout those tokens are the question, so the method is
  query-aware on the item it is scored on. Added later by addendum: `StreamingLLMPress(0.5)`, which keeps the first
  tokens and a recent window regardless of content, and `SnapKVPress(0.9)`.
- **Control:** the same model and engine with no press.
- **Anchor:** transformers serves no 8-bit KV cache, so there is no production anchor. The control is the anchor,
  declared with `--no-anchor`.

## 2. The context length

The control arm alone was run at three lengths with 100 items per cell, in RULER's base format. The table shows
control accuracy and the label from its 90% interval:

| task | 8K | 16K | 30K |
|---|---|---|---|
| vt_c2h4 | 0.734 in band | 0.704 in band | 0.676 in band |
| vt_c4h4 | 0.576 band-edge | 0.556 floor | not run at 100 items (0.50 on a 20-item smoke run) |
| niah_multikey_2 | not run | 1.000 saturated | 0.980 saturated |

Rule, fixed in advance: certify at the largest length where the control is in band, and run no saturated or floored
task. Result: vt_c2h4 at 30K, no other task. The harder needle variants in the default set were not tried, and the
word-counting tasks were not in the default set at the time. The base format was used for an instruct model, and the
control's outputs often continue with the task text after the answer. A later control-only run under the chat
template scored 0.392 on this cell, on the floor, so the format decides whether the task can be certified at all on
this model. Later runs also found cwe in band at both 16K and 30K (0.861 and 0.698), fwe in band at 16K, and qa_2
band-edge at both lengths. The data for one cell:

```
cd RULER/scripts/data
python prepare.py --save_dir "$PWD/../../../data/N16384" --benchmark synthetic --task vt_c4h4 \
    --tokenizer_path Qwen/Qwen2.5-7B-Instruct --tokenizer_type hf --max_seq_length 16384 --num_samples 100 \
    --model_template_type base
cd -
python contrib/hf_arm.py --model Qwen/Qwen2.5-7B-Instruct --data data/N16384/vt_c4h4/validation.jsonl \
    --task vt_c4h4 --out sweep/control_N16384 --n 100 --max-new 30
```

## 3. Determinism and the number of runs

Before the campaign, a 12-item probe of the control arm at 30K reproduced 11 of 12 items on re-run, and requesting
deterministic PyTorch kernels (`--deterministic`) did not change this. The engine was therefore treated as not
deterministic and the campaign uses three runs per arm with the two-stage bootstrap. The campaign's own 12-item
checks, run in the same process, then reproduced 12 of 12 for the control and both SnapKV arms and 10 of 12 for
StreamingLLM. Across the three full runs, outputs that differed from run 1 numbered 25 and 22 for the control, 15 and
21 for SnapKV 0.5, 16 and 14 for SnapKV 0.9, and 107 and 103 for StreamingLLM, of which 11 and 9, 6 and 6, 2 and 5,
and 12 and 14 changed the item's score. A 12-item check misses a change rate of one in twenty about half the time,
which is why the protocol now requires 60 items in a separate process.

## 4. The plan

`PLAN.md` records the margin, the band, the item count, the length, the task, the required pattern, each treatment's
settings, and the number of runs. Its hash and time were logged in the campaign directory on the machine that ran it,
before the first treatment arm ran. That log is not public, so the pre-registration cannot be verified by a third
party. The protocol now requires timestamp proofs committed beside the plan, which the second campaign has.

## 5. Producing the arms

```
for r in 1 2 3; do
  python contrib/hf_arm.py --model Qwen/Qwen2.5-7B-Instruct --data data/N30720/vt_c2h4/validation.jsonl \
      --task vt_c2h4 --out arms/control/run$r --max-new 30 $([ $r = 1 ] && echo --determinism-check 12)
  python contrib/hf_arm.py --model Qwen/Qwen2.5-7B-Instruct --data data/N30720/vt_c2h4/validation.jsonl \
      --task vt_c2h4 --out arms/snapkv_0.5/run$r --max-new 30 --press SnapKVPress --compression-ratio 0.5
done
```

The other two treatments use `--press StreamingLLMPress --compression-ratio 0.5` and
`--press SnapKVPress --compression-ratio 0.9`. The control runs are shared. A treatment's sidecar records the press,
the requested ratio, and the fraction of the KV cache actually kept, measured on the cache after prefill. The
`engaged_count` in these sidecars is the number of decoder layers, assigned by the producer at the time rather than
counted from the hooks the press installed, which the producer now does.

## 6. The judgment

```
E=examples/kvpress_qwen2.5-7b_vt_c2h4_30k
decodecert judge --no-anchor "transformers serves no fp8 KV cache; the bf16 control is the anchor" \
    --control $E/control/run1,$E/control/run2,$E/control/run3 \
    --treatment SnapKV@0.5=$E/snapkv_0.5/run1,$E/snapkv_0.5/run2,$E/snapkv_0.5/run3 \
    --treatment StreamingLLM@0.5=$E/streamingllm_0.5/run1,$E/streamingllm_0.5/run2,$E/streamingllm_0.5/run3 \
    --treatment SnapKV@0.9=$E/snapkv_0.9/run1,$E/snapkv_0.9/run2,$E/snapkv_0.9/run3 \
    --tasks vt_c2h4 --arm-kv control=hf:bfloat16 --expect-layers 28 \
    --arm-kv treatment@SnapKV@0.5=kvpress:SnapKVPress@0.5 \
    --arm-kv treatment@StreamingLLM@0.5=kvpress:StreamingLLMPress@0.5 \
    --arm-kv treatment@SnapKV@0.9=kvpress:SnapKVPress@0.9
```

This command re-judges the committed files. The `--arm-kv` pins hold the arms to the values the plan names. Output,
one block per treatment:

```
== treatment: SnapKV@0.5 ==
  vt_c2h4    control  500  0.681      -   0.678     +0.003  -0.003  +0.009  0.000   IN-BAND   NON-INFERIOR
    all-correct rate: treatment 0.110, anchor 0.094, control 0.094
  => CERTIFIABLE
== treatment: StreamingLLM@0.5 ==
  vt_c2h4    control  500  0.429      -   0.678     -0.249  -0.273  -0.224  0.000   IN-BAND   INFERIOR
    all-correct rate: treatment 0.048, anchor 0.094, control 0.094
  => FAILS: 1 inferior, 0 unresolved (every in-band task must pass).
== treatment: SnapKV@0.9 ==
  vt_c2h4    control  500  0.669      -   0.678     -0.009  -0.022  +0.004  0.000   IN-BAND   NON-INFERIOR
    all-correct rate: treatment 0.092, anchor 0.094, control 0.094
  => CERTIFIABLE
```

Each block also prints what each arm served and the run-to-run standard deviation of an item's score, 0.001 to 0.004.
The columns are explained in section 11 of the protocol. The call exits 1, because one of the three treatments fails.
Judging a treatment on its own exits 0 for the two SnapKV settings and 1 for StreamingLLM.

SnapKV keeping half of the cache is non-inferior within five points, lower bound 0.3 points below the control.
StreamingLLM keeping the same half is inferior by 22 to 27 points. It evicts by position, and the chains this task
tracks are spread through the prompt. Its outputs also change form: on more than half of the items the model answers
in prose instead of listing names, so the loss mixes eviction with a change in output format that the 30-token budget
cuts off. SnapKV keeping a tenth of the cache is non-inferior, lower bound 2.2 points below the control. That result
depends on the question being among the last 64 prompt tokens the method scores by. The campaign in
[`../kvpress_qwen2.5-7b_vt_c2h4_30k_prequestion/`](../kvpress_qwen2.5-7b_vt_c2h4_30k_prequestion/) compressed the
cache before the question and found both SnapKV settings inferior.

These verdicts hold for two-chain variable tracking at 30K on this model, in the base prompt format, with 30
generated tokens. They say nothing about other tasks, lengths, formats, or margins.

## 7. Publishing

```
for arm in control snapkv_0.5 streamingllm_0.5 snapkv_0.9; do for r in 1 2 3; do
  decodecert compact arms/$arm/run$r examples/kvpress_qwen2.5-7b_vt_c2h4_30k/$arm/run$r
done; done
```

Compaction replaces each prompt by its SHA-256 and reduces paths in the sidecars to file names. The compacted arms
give the same verdicts and are committed with the plan and the judge's output.
