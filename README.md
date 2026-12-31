# decodecert

decodecert certifies an approximate decode against its full-attention reference.

Papers and benchmarks for sparse, quantized, or evicted KV caches usually report a single mean accuracy delta.
`decodecert` replaces that with a decision procedure built from established statistical and systems checks:

- **Pre-registered margin.** How much loss is acceptable is fixed before the run.
- **Paired bounds.** A bias-corrected bootstrap gives bounds on the paired accuracy difference between the
  treatment and the full-attention anchor, one-sided at 0.025 each, the convention of non-inferiority trials. The
  verdict is non-inferior, inferior, or unresolved. A point estimate decides nothing.
- **Band.** A task counts only when the anchor's accuracy leaves room on both sides, inside [0.60, 0.90]. Tasks the
  anchor saturates or fails are reported and do not vote.
- **Intersection-union verdict.** Every in-band task must pass. One unresolved task blocks.
- **Required task family.** At least one in-band task must be one that an approximate decode is known to fail:
  variable tracking, where a decode that re-selects keys at every step can drop one hop of a chain, or word counting,
  where a decode that keeps only recently attended keys cannot count across the prompt.
- **Provenance.** Each arm must be what it is labeled and served under one configuration, and the to-be-certified treatment must
  have actually run its mechanism. A silent fall back to full attention passes everything and is rejected.
- **Two-stage bootstrap.** For engines that are not deterministic run to run, run-to-run variance enters the bound
  instead of being assumed away.

`decodecert` judges prediction files that you produce with your own engine. It does not run models. Judging needs
no GPU and no dependency beyond the Python standard library. A template producer for your own engine, and that template filled
in for Hugging Face transformers models, are included as worked examples, not as part of the tool
([contrib/README.md](contrib/README.md)).

None of these pieces is new. Assembling them into one procedure is. It was built for KV-cache approximations and
applies to any approximate decoding method.

```
pip install decodecert

decodecert judge --anchor runs/full-fp8 --control runs/full-bf16 --treatment runs/sparse \
                 --tasks vt_c4h4,niah_multikey_2,niah_multikey_3,niah_multivalue --delta 0.05
```

Each arm is a directory. The treatment may carry a name, `--treatment NAME=DIR`, which labels its block in the
output and lets several treatments be judged in one call. Without one, the directory's last component is the name. For every task named, the judge reads `<arm>/<task>.jsonl`, the predictions, and
`<arm>/<task>.jsonl.meta.json`, the record of how that arm was served:

```
runs/sparse/vt_c4h4.jsonl             runs/sparse/vt_c4h4.jsonl.meta.json
runs/sparse/niah_multikey_2.jsonl     runs/sparse/niah_multikey_2.jsonl.meta.json
...                                   and the same under runs/full-fp8/ and runs/full-bf16/
```

## The question, and the words

Reading fewer keys, or fewer bits, can change a model's output. The question is not "how close" but "no worse than
the reference by more than a stated margin, with a bound". That is the non-inferiority question from clinical
trials, and `decodecert` asks it task by task, with three arms answering the same items:

- the **treatment**, the decode under test,
- the **anchor**, the production full-attention arm it must be no worse than, for example full attention with an
  8-bit KV cache,
- the **control**, the unquantized full-attention arm, which checks the anchor and replaces it when the anchor is
  degenerate or absent.

A task whose anchor accuracy interval lies inside [0.60, 0.90] is **in band** and votes. A task above, below, or
across the band is reported and does not.

A task that cannot be judged produces **NO VERDICT** for the whole campaign, never a verdict over the tasks that
remained. A task cannot be judged when a prediction file is missing, when the arms were served under different
configurations, when an arm is not what it is labeled, when the treatment fell back to full attention, when there are too few
items, or when the anchor's own loss exceeds the margin.

The input files, the rules, and what a verdict states are in [docs/PROTOCOL.md](docs/PROTOCOL.md).

## What is in the repository

| path | what |
|---|---|
| `decodecert/` | the judge (`gate.py`), the command line (`judge`, `compact`), and the compaction that makes evidence shareable |
| `tests/` | 28 tests that run without a GPU. Every rule in the protocol that can be broken has a test that breaks it |
| `docs/PROTOCOL.md` | the reference: the input files, every rule the judge applies, and what a verdict states |
| `contrib/` | how to produce arms: a template producer for your own engine, the same template filled in for Hugging Face transformers models with or without kvpress, and a check that regenerated RULER prompts match a published arm |
| `examples/` | two real campaigns, each with every arm's predictions (prompts hashed), its pre-registered plan and the judge's output |
| `.github/workflows/` | tests on Python 3.10 to 3.13 with a re-judgment of the example campaign, and a tag-triggered release to PyPI by trusted publishing |

## The procedure

A certification is a campaign with seven steps. The judge is step six. The rest is what makes its verdict mean
something.

1. **Decide the arms.** The treatment is the decode under test. The anchor is the production full-attention arm. The
   control is the unquantized full-attention arm. If no production anchor exists, the control stands in and the reason is recorded
   (`--no-anchor`).
2. **Choose the context length from the anchor alone.** Run only the full-attention arms over a few lengths and keep
   the largest at which the anchor's accuracy interval sits inside the band. The treatment must not influence this
   choice.
3. **Check determinism and choose the number of runs.** Decode at least 60 items twice in separate processes. If any
   output differs, the campaign needs several runs per arm, at least two on the treatment and on the active anchor.
4. **Pre-register.** Write down the margin, the band, the item count, the length, the tasks, the required task family,
   the prompt format, every treatment's settings and the number of runs, and timestamp the plan with a proof that
   is committed beside it, before any treatment arm runs. Nothing is added after a verdict is seen. The timestamp
   is what makes the plan evidence rather than a promise: a party other than the author attests that this exact
   file existed before the results did, and a reader can check that without trusting us.
5. **Produce the arms.** Every arm answers the same prompts in the same order and writes a prediction file and a
   sidecar record (section 1 of the protocol). [contrib/](contrib/README.md) has a template producer for any
   engine and the same template filled in for transformers models. `--screen` gives a quick look at a small item
   count during this step. Its output says SCREEN and is never a certification.
6. **Judge.** `decodecert judge` prints a verdict per task and one for each treatment, with what every arm served
   and the judge's version.
7. **Publish the evidence.** `decodecert compact` replaces each prompt by its hash and strips paths from the records.
   The compacted arms judge identically and are small enough to commit beside the claim, as the examples here are.

[The example campaign](examples/kvpress_qwen2.5-7b_vt_c2h4_30k/README.md) follows these seven steps on real files.

## Two worked campaigns

Both are on methods we did not write: KV-compression settings from NVIDIA's [kvpress](https://github.com/NVIDIA/kvpress)
on Qwen2.5-7B-Instruct under Hugging Face transformers, two-chain variable tracking at 30K context, 500 items, three
runs per arm because that engine is not deterministic, and the unquantized full-attention arm as the anchor because
transformers serves no 8-bit KV cache. Each item has five answers and the score counts answers, so the all-correct
rate is shown beside it.

**First campaign**, compression after the full prompt, as kvpress's own pipeline does
([examples/kvpress_qwen2.5-7b_vt_c2h4_30k/](examples/kvpress_qwen2.5-7b_vt_c2h4_30k/)):

| treatment | KV kept | accuracy vs 0.678 | bounds, one-sided 0.025 each | all-correct rate vs 0.094 | verdict |
|---|---|---|---|---|---|
| SnapKV 50%, compressed with the question in the prompt | 0.500 | 0.681 | [-0.003, +0.009] | 0.110 | NON-INFERIOR |
| StreamingLLM 50%, compressed with the question in the prompt | 0.500 | 0.429 | [-0.273, -0.224] | 0.048 | INFERIOR |
| SnapKV 90%, compressed with the question in the prompt | 0.100 | 0.669 | [-0.022, +0.004] | 0.092 | NON-INFERIOR |

**Second campaign**, the same SnapKV settings with the cache compressed before the question is appended, pre-registered
with timestamp proofs ([examples/kvpress_qwen2.5-7b_vt_c2h4_30k_prequestion/](examples/kvpress_qwen2.5-7b_vt_c2h4_30k_prequestion/)):

| treatment | KV kept | accuracy vs 0.678 | bounds, one-sided 0.025 each | all-correct rate vs 0.096 | verdict |
|---|---|---|---|---|---|
| SnapKV 50%, compressed before the question | 0.499 | 0.560 | [-0.138, -0.098] | 0.020 | INFERIOR |
| SnapKV 90%, compressed before the question | 0.100 | 0.343 | [-0.360, -0.310] | 0.006 | INFERIOR |

A treatment is a decode configuration, and for a compression method that configuration includes when compression
happens relative to the question. SnapKV keeps the KV entries that the last 64 prompt tokens attended to. Compressed
with the question in the prompt, those tokens are the question and the method keeps what the answer needs. Compressed
before the question, as a cache is when a stored document is queried later, when chat history is compressed between
turns, or when a prefix is shared across requests, the method chooses blind and loses 10 to 14 points at half the
cache and 31 to 36 at a tenth. The two campaigns certify two treatments, and the method's name alone does not say
which. On this task, SnapKV is certifiable for a request that arrives with its question and not for a cache compressed
before the question exists.

Each campaign directory holds the plan written before the run, every arm's predictions with prompts replaced by
hashes that can be checked against regenerated RULER data, and the judge's output. On every push, the test suite runs
the judge on these files again. If a change to the judge altered any recorded verdict, the run would fail. Each
directory's README follows its campaign step by step.

Licensed under Apache-2.0. Copyright 2026 The decodecert Authors.
