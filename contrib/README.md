# Producing arms

`decodecert` judges prediction files. This directory holds what you need to produce them. None of it is part of the
installed package. Run it from a checkout of this repository.

- `arm_template.py`: a producer for your own engine. Fill in one function and a few constants.
- `hf_arm.py`: the template filled in for Hugging Face transformers models, with or without a kvpress compression
  method. It produced the example campaign.
- `check_prompts.py`: confirms that regenerated RULER prompts are the ones a published arm answered.

## The prompts

RULER generates prompts from a fixed seed. The same RULER commit, tokenizer, task, length, and item count reproduce
the same prompts byte for byte, so prompts are not stored in this repository. Only their SHA-256 hashes are. Clone
RULER next to this checkout (`git clone https://github.com/NVIDIA/RULER` and `pip install -r RULER/requirements.txt`),
and record its commit in your plan. Its generator must be run from its own directory, so give it an absolute output
path:

```
cd RULER/scripts/data
python prepare.py --save_dir "$PWD/../../../data/N30720" --benchmark synthetic --task vt_c2h4 \
    --tokenizer_path Qwen/Qwen2.5-7B-Instruct --tokenizer_type hf --max_seq_length 30720 --num_samples 500 \
    --model_template_type base
cd -
python contrib/check_prompts.py data/N30720/vt_c2h4/validation.jsonl \
    examples/kvpress_qwen2.5-7b_vt_c2h4_30k/control/run1/vt_c2h4.jsonl
```

The check prints how many of the 500 regenerated prompts hash to the published values.

Two features of RULER's prompts matter for a campaign. The data file carries an `answer_prefix` that the producers
append to the prompt, as RULER does. For variable tracking it tells the model how many names to produce, which is why
that task is scored by the fraction of names found. And the `--model_template_type base` above produces completion
style prompts. An instruct model is served with its chat template, and the producers can wrap the prompt in it
(`--chat-template`). The choice moves the reference's accuracy and must be the same for every arm, so it is recorded
in the sidecar as `prompt_template` and compared by the judge.

## Your own engine

Copy `arm_template.py` and fill in two things.

**`ENGINE`**, the identity of the arm: `model`, `max_model_len`, `tp`, `device`, `prompt_template`, and `kv_served`.
All but the last must be identical across the three arms of a campaign. `max_model_len` is the longest prompt plus the
generation length. `kv_served` is a short string saying what this arm served, for example `fp8` for the anchor,
`bf16` for the control, and a name of your own for the treatment. It does not have to be a dtype. The judge requires
the three arms' values to differ and an arm's runs to agree, prints them in the report, and compares them with
`--arm-kv` if you pin them. It cannot know whether the string is true. That is what the sidecar attests.

**`decode(ctx, prompt, max_new_tokens)`**, which greedy-decodes one prompt with your engine and returns the output
text and two numbers: the attention layers on which the approximate path ran for this item, and the decode steps that
fell back to full attention. A full-attention arm returns zeros. The judge requires the first to be positive and
divisible by `tp`, and equal to the layer count times `tp` when you pass `--expect-layers`. It requires the second to
be zero. If engagement varies by item, for example because short prompts fall below a threshold, report the layers
for the item at hand. The template takes the count from the first item. If your engine cannot report these numbers,
judge with `--engagement ignore` and state that with the verdict.

The template does the rest: it builds each prompt as RULER does, writes the rows in file order so arms pair by
position, writes the sidecar, and with `--determinism-check N` decodes the first N items again in a fresh process and
records whether every output was byte-identical. The judge requires N of at least 60 for a single-run certification.
Any difference means the engine is not deterministic for this purpose, and the campaign then needs several runs per
arm. The template decodes one prompt at a time. An engine that batches may be used if the check still passes.

The three arms: the treatment is your approximate decode. The control is the same serving stack with the
approximation switched off. The anchor is the production full-attention arm. For an engine served through vLLM that
is the same server with its 8-bit KV cache. If no such arm exists, judge with `--no-anchor REASON`.

Before any treatment arm runs, write the plan (protocol section 10) and timestamp it. An RFC 3161 proof takes one
command pair, and an OpenTimestamps proof one more (`pip install opentimestamps-client`):

```
openssl ts -query -data PLAN.md -sha256 -cert -out PLAN.md.tsq
curl -s -H 'Content-Type: application/timestamp-query' --data-binary @PLAN.md.tsq https://freetsa.org/tsr > PLAN.md.tsr
ots stamp PLAN.md
```

Commit `PLAN.md.tsr` and `PLAN.md.ots` beside the plan. To verify later: `openssl ts -verify -data PLAN.md -in
PLAN.md.tsr -CAfile cacert.pem -untrusted tsa.crt` with the authority's two certificates, and `ots verify PLAN.md.ots`.

## The reference producer

Requirements: a CUDA GPU with room for the model and one prompt's KV cache (a 7B model at 30K context used 22 GB),
`pip install decodecert[hf]` for torch, transformers, kvpress, and accelerate, and the RULER checkout above.

A control arm and a treatment arm from the same data file, each with the 60-item determinism check:

```
python contrib/hf_arm.py --model Qwen/Qwen2.5-7B-Instruct --data data/N30720/vt_c2h4/validation.jsonl \
    --task vt_c2h4 --out arms/control/run1 --max-new 30 --determinism-check 60
python contrib/hf_arm.py --model Qwen/Qwen2.5-7B-Instruct --data data/N30720/vt_c2h4/validation.jsonl \
    --task vt_c2h4 --out arms/snapkv_0.5/run1 --max-new 30 --press SnapKVPress --compression-ratio 0.5 \
    --determinism-check 60
```

`--max-new` is RULER's `tokens_to_generate` for the task: 30 for variable tracking, 128 for the needle tasks, 120 for
`cwe`, 50 for `fwe`, 32 for the `qa` tasks. Pass `--max-model-len` as the campaign's length plus `--max-new`, the same
number for every arm, so the judge's configuration check holds across arms produced at different times. For a method
that chooses what to keep by looking at the prompt, `--question-marker TEXT` compresses only the prompt before the
last occurrence of TEXT and feeds the rest uncompressed, which tests the method on a question it has not seen. The
second example campaign used `--question-marker $'\nQuestion:'`. For a first look, add `--n 20` and judge with `--screen`. Twenty items at 30K
take about two minutes per arm on one GH200.

The producer writes `kv_served` as `hf:<dtype>` for a full-attention arm and `kvpress:<Press>@<ratio>` for a
treatment. kvpress compresses the cache once after prefill and then decodes with ordinary attention, so the
engagement counters are defined for it as: `engaged_count` is the number of modules the press hooked, counted inside
the press context, and `ran_dense_count` is the number of items on which the press evicted nothing. The sidecar also
records the fraction of the KV cache actually kept, measured on the cache after prefill, and `prompt_template`.

Judge:

```
decodecert judge --no-anchor "transformers serves no fp8 KV cache; the bf16 control is the anchor" \
    --control arms/control/run1 --treatment snapkv=arms/snapkv_0.5/run1 --tasks vt_c2h4 --expect-layers 28
```

With several runs per arm, list them: `--control arms/control/run1,arms/control/run2,arms/control/run3`.
