#!/usr/bin/env python3
"""hf_arm.py: produce one arm of a decodecert campaign with a Hugging Face transformers model, optionally under a
kvpress KV-cache compression method (the treatment), from a RULER task file.

    python contrib/hf_arm.py --model Qwen/Qwen2.5-7B-Instruct --data .../vt_c4h4/validation.jsonl --task vt_c4h4 \
        --out arms/control --max-new 30                                   # the full-attention control arm
    python contrib/hf_arm.py ... --out arms/snapkv --press SnapKVPress --compression-ratio 0.5   # a treatment arm

Writes <out>/<task>.jsonl in RULER's prediction format (index, input, outputs, pred) and the sidecar
<out>/<task>.jsonl.meta.json that `decodecert judge` reads (docs/PROTOCOL.md section 1). Both arms must be produced by this same
script from the same data file so that items pair by position and the prompts match.

What the sidecar records for a kvpress treatment, and how the judge's checks map onto it:
  kv_served        "kvpress:<Press>@<ratio>" for a treatment, "hf:<dtype>" for a full-attention arm   (--arm-kv)
  engaged_count    the number of modules the press actually hooked, counted inside the press context  (--expect-layers)
  ran_dense_count  items on which the press evicted nothing (measured KV kept ratio >= 0.999)
kvpress compresses the cache once after prefill and decodes with ordinary attention, so these two counters are
defined for it as above rather than as layers and steps of an approximate decode path.
  kv_kept_ratio    mean over items of (compressed context length / prompt length), measured on the cache itself
A full-attention arm records engaged_count 0 and no kept ratio.

Decoding is greedy at batch size 1. `--determinism-check N` re-runs the first N items after the pass and records
whether the predictions were byte-identical, which is what justifies certifying on a single run (PROTOCOL.md section 9).

Requires: torch, transformers, kvpress, accelerate (pip install decodecert[hf]). This script itself is run from a
checkout of the repository and is not part of the wheel. A CUDA GPU with room for the model plus one
prompt's KV cache: a 7B model at 30K context fits in 24 GB.
"""
import argparse
import json
import os
import sys
import time


def load_rows(path, n):
    rows = []
    with open(path) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
            if n and len(rows) >= n:
                break
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True, help="RULER <task>/validation.jsonl")
    ap.add_argument("--task", required=True, help="task name. The output file is <out>/<task>.jsonl")
    ap.add_argument("--out", required=True, help="arm directory (created)")
    ap.add_argument("--n", type=int, default=0, help="items to run (0 = all)")
    ap.add_argument("--max-new", type=int, required=True, help="tokens to generate (RULER's tokens_to_generate)")
    ap.add_argument("--max-model-len", type=int, default=None,
                    help="the campaign's context length plus --max-new, identical across arms by declaration (the judge "
                         "compares it). Default: the longest prompt actually seen plus --max-new, which can differ by a "
                         "token between arms that tokenize the prompt differently")
    ap.add_argument("--press", default=None, help="a kvpress class name, e.g. SnapKVPress, StreamingLLMPress, "
                                                  "TOVAPress, ExpectedAttentionPress, KnormPress. Omit for a full-attention arm")
    ap.add_argument("--compression-ratio", type=float, default=0.5, help="fraction of the context KV to evict")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16"])
    ap.add_argument("--attn", default="sdpa", help="attn_implementation (sdpa or flash_attention_2)")
    ap.add_argument("--no-answer-prefix", action="store_true",
                    help="do not append RULER's answer_prefix to the prompt (default: append, as RULER does)")
    ap.add_argument("--determinism-check", type=int, default=0,
                    help="after the pass, decode the first N items again in a fresh process and record whether every "
                         "output was byte-identical. The judge requires at least 60 for a single-run certification")
    ap.add_argument("--chat-template", action="store_true",
                    help="wrap the prompt in the tokenizer's chat template (an instruct model's serving format). "
                         "Default: RULER's base format. Recorded as prompt_template in the sidecar")
    ap.add_argument("--question-marker", default=None, metavar="TEXT",
                    help="compress the prompt only up to the last occurrence of TEXT, then feed the rest (the question "
                         "and the answer prefix) uncompressed, as kvpress's own pipeline does. Tests a method on a "
                         "prompt whose question it has not seen when it chose what to keep. Recorded in the sidecar")
    ap.add_argument("--_recheck-out", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--deterministic", action="store_true",
                    help="ask PyTorch for deterministic kernels (CUBLAS_WORKSPACE_CONFIG=:4096:8, "
                         "use_deterministic_algorithms, no reduced-precision bf16 reductions). Recorded in the sidecar")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    if a.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    if a.deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
    press = None
    press_layers = 0
    if a.press:
        import kvpress
        cls = getattr(kvpress, a.press)
        press = cls(compression_ratio=a.compression_ratio)

    rows = load_rows(a.data, a.n)
    os.makedirs(a.out, exist_ok=True)
    out_path = os.path.join(a.out, f"{a.task}.jsonl")
    dtype = getattr(torch, a.dtype)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype, attn_implementation=a.attn,
                                                 device_map=a.device)
    model.eval()
    n_layers = model.config.num_hidden_layers
    if press is not None:
        press_layers = n_layers           # replaced below by the number of modules the press actually hooked
    eos_ids = set()
    if tok.eos_token_id is not None:
        eos_ids.add(tok.eos_token_id)
    gen_cfg_eos = getattr(model.generation_config, "eos_token_id", None)
    if gen_cfg_eos is not None:
        eos_ids.update(gen_cfg_eos if isinstance(gen_cfg_eos, (list, tuple)) else [gen_cfg_eos])

    def prompt_of(r):
        text = r["input"] + ("" if a.no_answer_prefix else r.get("answer_prefix", ""))
        if a.chat_template:
            text = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                           add_generation_prompt=True)
        return text

    hooked_layers = 0

    @torch.no_grad()
    def run_item(r):
        """Greedy decode of one item. Prefill inside the press context (that is where kvpress compresses), then a
        manual token loop with position ids continuing from the ORIGINAL prompt length, as kvpress's own pipeline
        does. The compressed cache is shorter than the prompt, so generate() cannot be handed the prompt again."""
        full = prompt_of(r)
        if a.question_marker and press is not None and a.question_marker in full:
            cut = full.rindex(a.question_marker)
            ctx_text, q_text = full[:cut], full[cut:]
        else:
            ctx_text, q_text = full, ""
        ids = tok(ctx_text, return_tensors="pt", add_special_tokens=True).input_ids.to(a.device)
        L_ctx = ids.shape[1]
        cache = DynamicCache()
        if press is not None:
            with press(model):
                nonlocal hooked_layers
                hooked_layers = max(hooked_layers, sum(1 for m in model.modules() if getattr(m, "_forward_hooks", None)))
                out = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        else:
            out = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        kept = cache.get_seq_length()
        L = L_ctx
        if q_text:
            q_ids = tok(q_text, return_tensors="pt", add_special_tokens=False).input_ids.to(a.device)
            pos = torch.arange(L_ctx, L_ctx + q_ids.shape[1], device=a.device).unsqueeze(0)
            out = model(input_ids=q_ids, past_key_values=cache, use_cache=True, position_ids=pos, logits_to_keep=1)
            L = L_ctx + q_ids.shape[1]
        gen = []
        logits = out.logits[:, -1, :]
        for step in range(a.max_new):
            nxt = int(torch.argmax(logits, dim=-1).item())
            gen.append(nxt)
            if nxt in eos_ids:
                break
            pos = torch.tensor([[L + step]], device=a.device)
            out = model(input_ids=torch.tensor([[nxt]], device=a.device), past_key_values=cache, use_cache=True,
                        position_ids=pos, logits_to_keep=1)
            logits = out.logits[:, -1, :]
        text = tok.decode(gen, skip_special_tokens=True)
        return text, L, kept

    preds, kept_ratios, t0 = [], [], time.time()
    max_prompt = 0
    with open(out_path, "w") as f:
        for i, r in enumerate(rows):
            text, L, kept = run_item(r)
            max_prompt = max(max_prompt, L)
            kept_ratios.append(kept / L)
            preds.append(text)
            f.write(json.dumps({"index": r["index"], "pred": text, "input": r["input"], "outputs": r["outputs"]},
                               ensure_ascii=False) + "\n")
            if (i + 1) % 10 == 0 or i + 1 == len(rows):
                el = time.time() - t0
                print(f"[hf_arm] {i + 1}/{len(rows)} items, {el / (i + 1):.1f} s/item, kept ratio "
                      f"{sum(kept_ratios) / len(kept_ratios):.3f}, prompt tokens max {max_prompt}", flush=True)
    det = None
    if a.determinism_check and not a._recheck_out:
        import subprocess, tempfile
        k = min(a.determinism_check, len(rows))
        with tempfile.TemporaryDirectory() as tmp:
            argv = [x for x in sys.argv[1:]]
            for flag in ("--determinism-check", "--out", "--n"):
                while flag in argv:
                    i = argv.index(flag); del argv[i:i + 2]
            subprocess.run([sys.executable, sys.argv[0], *argv, "--n", str(k), "--out", tmp, "--_recheck-out", tmp],
                           check=True)
            again = [json.loads(l)["pred"] for l in open(os.path.join(tmp, f"{a.task}.jsonl"))]
        differing = [r["index"] for r, p, q in zip(rows[:k], preds[:k], again) if p != q]
        example = next(({"index": r["index"], "run1": p, "run2": q} for r, p, q in zip(rows[:k], preds[:k], again)
                        if p != q), None)
        det = {"items": k, "identical": k - len(differing), "byte_identical": not differing, "fresh_process": True,
               "differing_indices": differing, "example": example}
        print(f"[hf_arm] determinism: {k - len(differing)}/{k} items byte-identical in a fresh process"
              + (f". First difference at index {example['index']}: {example['run1']!r} vs {example['run2']!r}"
                 if example else ""), flush=True)

    ran_dense = sum(1 for x in kept_ratios if x >= 0.999) if press is not None else 0
    meta = {
        "model": a.model, "task": a.task, "n_prompts": len(rows),
        "max_model_len": a.max_model_len if a.max_model_len else max_prompt + a.max_new,
        "prompt_tokens_max": max_prompt, "max_new_tokens": a.max_new, "tp": 1,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "engine": "transformers", "transformers_version": __import__("transformers").__version__,
        "torch_version": torch.__version__, "dtype": a.dtype, "attn_implementation": a.attn,
        "answer_prefix_appended": not a.no_answer_prefix, "prompt_template": "chat" if a.chat_template else "base",
        "compressed_before_question": bool(a.question_marker) if press is not None else None,
        "question_marker": a.question_marker if press is not None else None,
        "decoding": "greedy, batch 1",
        "deterministic_kernels_requested": a.deterministic,
        "kv_served": (f"kvpress:{a.press}@{a.compression_ratio}" if press is not None else f"hf:{a.dtype}"),
        "engaged_count": (hooked_layers or press_layers) if press is not None else 0, "ran_dense_count": ran_dense,
        "num_hidden_layers": n_layers,
        "wall_s": round(time.time() - t0, 1), "determinism": det,
    }
    if press is not None:
        meta["kvpress"] = {"press": a.press, "compression_ratio": a.compression_ratio,
                           "version": __import__("importlib.metadata").metadata.version("kvpress"),
                           "kv_kept_ratio_mean": round(sum(kept_ratios) / len(kept_ratios), 4),
                           "kv_kept_ratio_min": round(min(kept_ratios), 4),
                           "kv_kept_ratio_max": round(max(kept_ratios), 4)}
    with open(out_path + ".meta.json", "w") as f:
        json.dump(meta, f, indent=1)
    print(f"[hf_arm] wrote {out_path} (+ .meta.json)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
