"""Compaction: make a campaign's predictions shareable without the prompts.

Each item's `input` (the full prompt, often tens of thousands of tokens) is replaced by `sha256:<hex>` and its
length is kept as `input_chars`. Sidecar values that look like filesystem paths are reduced to their basenames. The
judge's scores depend only on `pred` and `outputs`, and its pairing firewall compares `input` values for equality,
so compacted arms judge identically to the originals and can be checked against each other."""
import hashlib
import json
import os


def compact_row(row):
    out = dict(row)
    inp = row.get("input")
    if isinstance(inp, str) and not inp.startswith("sha256:"):
        out["input"] = "sha256:" + hashlib.sha256(inp.encode("utf-8")).hexdigest()
        out["input_chars"] = len(inp)
    out.pop("others", None)
    return out


def compact_meta(meta):
    def fix(v):
        # a filesystem path, not a model id such as "org/model": absolute, home-relative or dot-relative
        if isinstance(v, str) and v.startswith(("/", "~", "./", "../")):
            return os.path.basename(v.rstrip("/"))
        if isinstance(v, dict):
            return {k: fix(x) for k, x in v.items()}
        if isinstance(v, list):
            return [fix(x) for x in v]
        return v
    return fix(meta)


def compact_dir(src, dst):
    os.makedirs(dst, exist_ok=True)
    n = 0
    for name in sorted(os.listdir(src)):
        p = os.path.join(src, name)
        if name.endswith(".jsonl"):
            with open(p) as f, open(os.path.join(dst, name), "w") as o:
                for line in f:
                    if line.strip():
                        o.write(json.dumps(compact_row(json.loads(line)), ensure_ascii=False) + "\n")
            n += 1
        elif name.endswith(".meta.json"):
            with open(p) as f:
                meta = json.load(f)
            with open(os.path.join(dst, name), "w") as o:
                json.dump(compact_meta(meta), o, indent=1)
            n += 1
    return n
