#!/usr/bin/env python3
"""arm_template.py: a producer for your own engine. Fill in `decode()` and the ENGINE constants, and this writes one arm
of a decodecert campaign in the shape the judge reads (docs/PROTOCOL.md section 1). Standard library only.

    python contrib/arm_template.py --data .../vt_c2h4/validation.jsonl --task vt_c2h4 --out arms/treatment/run1 \
        --max-new 30 --determinism-check 12

What you supply:
  ENGINE        the identity of the arm: model, context length, tensor parallelism, device, and the KV dtype served.
                Every arm of a campaign must report the same model, max_model_len, tp and device, or the judge
                refuses to compare them.
  decode()      given one prompt, return the greedy generation and a small record of what the engine did on it:
                how many attention layers ran the approximate path, and whether any decode step fell back to the
                full-attention path. For a full-attention arm (anchor or control) return zeros.

What this file does with it:
  - builds each prompt the way RULER does (input + answer_prefix) so every arm sees identical prompts,
  - writes <out>/<task>.jsonl with index, input, outputs and pred, in file order, so arms pair by position,
  - sums the per-item engine records into the sidecar counters the judge checks:
        engaged_count    attention layers on which the approximate path ran, times tp (taken from the first item,
                         because the judge compares it with layers x tp, not with layers x items),
        ran_dense_count  decode steps across all items on which the engine fell back to full attention (must be 0),
  - with --determinism-check N, decodes the first N items again in a fresh process and records whether every output
    was byte-identical. The judge requires N of at least 60 for a single-run certification. If any output differed,
    produce several runs per arm and give them all to the judge (PROTOCOL.md section 9).

The control arm should be the same serving stack with the approximation switched off, or the full-attention engine the
treatment is a drop-in for, so that the only difference between arms is the decode. The anchor is the production
full-attention arm (for example an 8-bit KV cache). If no such arm exists, judge with --no-anchor and say why.
"""
import argparse
import json
import os
import sys
import time

# ---------------------------------------------------------------------------------------------------------------
# 1. Identity of this arm. Change every value. `kv_served` is the string you will pass to the judge as
#    --arm-kv treatment=... (or anchor=..., control=...), so that each arm proves it is what it is labeled.
ENGINE = {
    "model": "org/model-name",          # the checkpoint, identical across the three arms
    "max_model_len": 30720,             # longest prompt plus generation length, identical across arms
    "tp": 1,                            # tensor parallelism, identical across arms
    "device": "GPU model",              # identical across arms
    "kv_served": "my_sparse_kv",        # what this arm served, any short string: "my_sparse_kv", "fp8", "bf16"
    "engine": "my-engine 1.2.3",        # free text: engine and version, for the record
    "prompt_template": "base",          # "base" (RULER's format) or "chat", identical across arms
}


def setup():
    """Load the model once. Return whatever decode() needs (a client, a model object, nothing)."""
    raise NotImplementedError("load your engine here")


def decode(ctx, prompt, max_new_tokens):
    """Greedy-decode one prompt with your engine.

    Return (text, record) where text is the generated string and record is a dict with:
        "engaged_layers":  int, attention layers on which the approximate path ran for this item (0 for a full-attention arm)
        "fallback_steps": int, decode steps on this item that fell back to the full-attention path (0 if none)
    Any other keys are kept in the sidecar under "items_extra" summary (mean over items) if numeric.
    """
    raise NotImplementedError("call your engine here")


# ---------------------------------------------------------------------------------------------------------------
# 2. The rest is engine-independent. It decodes one prompt at a time. An engine that batches may be used if the
#    determinism check still passes.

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
    ap.add_argument("--data", required=True, help="RULER <task>/validation.jsonl")
    ap.add_argument("--task", required=True, help="task name. The output file is <out>/<task>.jsonl")
    ap.add_argument("--out", required=True, help="arm directory (created)")
    ap.add_argument("--n", type=int, default=0, help="items to run (0 = all)")
    ap.add_argument("--max-new", type=int, required=True, help="tokens to generate (RULER's tokens_to_generate)")
    ap.add_argument("--no-answer-prefix", action="store_true",
                    help="do not append RULER's answer_prefix to the prompt (default: append, as RULER does)")
    ap.add_argument("--determinism-check", type=int, default=0,
                    help="after the pass, decode the first N items again in a fresh process and record whether every "
                         "output was byte-identical. The judge requires at least 60 for a single-run certification")
    ap.add_argument("--_recheck-out", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()

    rows = load_rows(a.data, a.n)
    os.makedirs(a.out, exist_ok=True)
    out_path = os.path.join(a.out, f"{a.task}.jsonl")
    ctx = setup()

    def prompt_of(r):
        return r["input"] + ("" if a.no_answer_prefix else r.get("answer_prefix", ""))

    preds, records, t0 = [], [], time.time()
    with open(out_path, "w") as f:
        for i, r in enumerate(rows):
            text, rec = decode(ctx, prompt_of(r), a.max_new)
            preds.append(text)
            records.append(rec)
            f.write(json.dumps({"index": r["index"], "pred": text, "input": r["input"], "outputs": r["outputs"]},
                               ensure_ascii=False) + "\n")
            if (i + 1) % 10 == 0 or i + 1 == len(rows):
                print(f"[arm] {i + 1}/{len(rows)} items, {(time.time() - t0) / (i + 1):.1f} s/item", flush=True)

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
        det = {"items": k, "identical": k - len(differing), "byte_identical": not differing, "fresh_process": True,
               "differing_indices": differing}
        print(f"[arm] determinism: {k - len(differing)}/{k} items byte-identical in a fresh process", flush=True)

    engaged = int(records[0].get("engaged_layers", 0)) if records else 0
    ran_dense = sum(int(r.get("fallback_steps", 0)) for r in records)
    extra = {}
    for key in {k for r in records for k in r} - {"engaged_layers", "fallback_steps"}:
        vals = [r[key] for r in records if isinstance(r.get(key), (int, float))]
        if vals:
            extra[key + "_mean"] = round(sum(vals) / len(vals), 4)
    meta = {**ENGINE, "task": a.task, "n_prompts": len(rows), "max_new_tokens": a.max_new,
            "answer_prefix_appended": not a.no_answer_prefix, "decoding": "greedy",
            "engaged_count": engaged * int(ENGINE.get("tp", 1)), "ran_dense_count": ran_dense,
            "items_extra": extra, "wall_s": round(time.time() - t0, 1), "determinism": det}
    with open(out_path + ".meta.json", "w") as f:
        json.dump(meta, f, indent=1)
    print(f"[arm] wrote {out_path} (+ .meta.json)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
