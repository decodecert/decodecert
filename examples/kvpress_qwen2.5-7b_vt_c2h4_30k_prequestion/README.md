# SnapKV with compression before the question, Qwen2.5-7B-Instruct, vt_c2h4 at 30K

The campaign in [`../kvpress_qwen2.5-7b_vt_c2h4_30k/`](../kvpress_qwen2.5-7b_vt_c2h4_30k/) found SnapKV non-inferior
at 50% and at 90% eviction. SnapKV keeps the KV entries that the last 64 prompt tokens attended to, and in RULER's
layout those tokens are the question. This campaign asks whether the two verdicts hold when the cache is compressed
before the question is appended, which is how a cache is compressed when the question is not yet known.

| treatment | KV kept | accuracy | bounds (one-sided 0.025 each) | all-correct rate | verdict |
|---|---|---|---|---|---|
| `SnapKVPress(0.5)`, compressed before the question | 0.499 | 0.560 | [-0.138, -0.098] | 0.020 | INFERIOR, FAILS |
| `SnapKVPress(0.9)`, compressed before the question | 0.100 | 0.343 | [-0.360, -0.310] | 0.006 | INFERIOR, FAILS |

Control accuracy 0.678, all-correct rate 0.096. Task vt_c2h4 at N = 30720, 500 items, three runs per arm.

These are different treatments from the first campaign's, not re-judgments of them. A treatment is a decode
configuration, and when compression happens relative to the question is part of it. Compressed before the question,
SnapKV chooses what to keep without seeing what will be asked and loses 10 to 14 points at half the cache and 31 to
36 at a tenth. That is the condition of a stored document queried later, chat history compressed between turns, or a
prefix shared across requests. The first campaign's passes hold for the other condition, a request that arrives with
its question in the prompt. On this task SnapKV is certifiable in that condition and not in this one, and a deployment
that compresses before the question should expect the loss measured here rather than the method's published number.

## The plan and its proofs

`PLAN.md` was written before any treatment arm ran and records no expected outcome. Two timestamp proofs sit beside
it: `PLAN.md.tsr`, an RFC 3161 reply from freetsa.org issued 2026-12-02 17:27:41 UTC, verifiable offline with the two
certificates under `tsa/`, and `PLAN.md.ots`, an OpenTimestamps proof anchored in the Bitcoin blockchain. The first
treatment run started at 17:28:10 UTC. To verify:

```
cd examples/kvpress_qwen2.5-7b_vt_c2h4_30k_prequestion
openssl ts -verify -data PLAN.md -in PLAN.md.tsr -CAfile tsa/freetsa_cacert.pem -untrusted tsa/freetsa_tsa.crt
ots verify PLAN.md.ots
```

## Two attempts

The plan said the three control runs of the earlier campaign would be reused. The judge refused that: those sidecars
were written by an earlier producer version without the `prompt_template` key, and their `max_model_len` was the
measured longest prompt, one token shorter than the treatments' because splitting the prompt at the question moves a
token boundary. The judge reported a configuration mismatch and NO VERDICT, which is the rule working as intended.
The first attempt's treatment arms scored 0.562, 0.561, 0.562 and 0.342, 0.344, 0.344 and are kept on the machine that
ran them, not here.

The producer was then changed so that `max_model_len` is declared, the campaign's length plus the generation length,
identical across arms by construction, with the measured prompt length recorded separately. All nine arms, three
controls and six treatment runs, were produced again under that one producer version with the same prompts and the
same settings, and judged. That second attempt is the one in this directory. Re-producing the controls is a deviation
from the plan's text, forced by the judge, and it changed no setting the plan fixed.

## Files

- `PLAN.md`, `PLAN.md.tsr`, `PLAN.md.ots`, `tsa/`: the pre-registration and its proofs.
- `control/`, `snapkv_preq_0.5/`, `snapkv_preq_0.9/`: three runs each, prompts replaced by their SHA-256. The prompts
  are byte-identical to the earlier campaign's, and `contrib/check_prompts.py` confirms regenerated RULER prompts
  against them.
- `judge.log`, `verdict.json`: the judge's output.

## How the arms were produced

The 60-item fresh-process determinism checks on run 1 reproduced 55 of 60 for the control, 55 of 60 for SnapKV 0.5
and 57 of 60 for SnapKV 0.9, so three runs per arm were required. The producer's `--question-marker` splits the prompt
at the last `\nQuestion:`, applies the press to the prefill of the text before it, then feeds the question and answer
prefix with the cache already compressed. The sidecar records `compressed_before_question: true` and the measured
fraction of the cache kept.

```
for r in 1 2 3; do
  python contrib/hf_arm.py --model Qwen/Qwen2.5-7B-Instruct --data data/N30720/vt_c2h4/validation.jsonl \
      --task vt_c2h4 --out arms/control/run$r --max-new 30 --max-model-len 30750 \
      $([ $r = 1 ] && echo --determinism-check 60)
  python contrib/hf_arm.py --model Qwen/Qwen2.5-7B-Instruct --data data/N30720/vt_c2h4/validation.jsonl \
      --task vt_c2h4 --out arms/snapkv_preq_0.5/run$r --max-new 30 --max-model-len 30750 \
      --press SnapKVPress --compression-ratio 0.5 --question-marker $'\nQuestion:' \
      $([ $r = 1 ] && echo --determinism-check 60)
done
```

The 0.9 arms use `--compression-ratio 0.9`.

## The judgment

```
E=examples/kvpress_qwen2.5-7b_vt_c2h4_30k_prequestion
decodecert judge --no-anchor "transformers serves no fp8 KV cache; the bf16 control is the anchor" \
    --control $E/control/run1,$E/control/run2,$E/control/run3 \
    --treatment SnapKV-prequestion@0.5=$E/snapkv_preq_0.5/run1,$E/snapkv_preq_0.5/run2,$E/snapkv_preq_0.5/run3 \
    --treatment SnapKV-prequestion@0.9=$E/snapkv_preq_0.9/run1,$E/snapkv_preq_0.9/run2,$E/snapkv_preq_0.9/run3 \
    --tasks vt_c2h4 --arm-kv control=hf:bfloat16 --expect-layers 28 \
    --arm-kv treatment@SnapKV-prequestion@0.5=kvpress:SnapKVPress@0.5 \
    --arm-kv treatment@SnapKV-prequestion@0.9=kvpress:SnapKVPress@0.9
```

```
== treatment: SnapKV-prequestion@0.5 ==
  vt_c2h4    control  500  0.560      -   0.678     -0.118  -0.138  -0.098  0.000   IN-BAND   INFERIOR
    all-correct rate: treatment 0.020, anchor 0.096, control 0.096
  => FAILS: 1 inferior, 0 unresolved (every in-band task must pass).
== treatment: SnapKV-prequestion@0.9 ==
  vt_c2h4    control  500  0.343      -   0.678     -0.335  -0.360  -0.310  0.000   IN-BAND   INFERIOR
    all-correct rate: treatment 0.006, anchor 0.096, control 0.096
  => FAILS: 1 inferior, 0 unresolved (every in-band task must pass).
```

The call exits 1. These verdicts hold for two-chain variable tracking at 30K on this model in the base prompt
format with 30 generated tokens, with the cache compressed before the question. Together with the earlier campaign
they say one thing about SnapKV on this task: it is non-inferior when it can see the question and inferior when it
cannot.
