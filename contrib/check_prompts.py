#!/usr/bin/env python3
"""check_prompts.py: confirm that regenerated RULER prompts are the ones a compacted arm was answered on.

    python contrib/check_prompts.py <regenerated validation.jsonl> <compacted <task>.jsonl>

The compacted arm carries `sha256:<hex>` in place of each prompt. RULER generates prompts from a fixed seed, so the
same tokenizer, task, length and item count reproduce them exactly, and the hashes should match item by item.
"""
import hashlib
import json
import sys


def main(gen_path, arm_path):
    gen = [json.loads(l) for l in open(gen_path) if l.strip()]
    arm = [json.loads(l) for l in open(arm_path) if l.strip()]
    n = min(len(gen), len(arm))
    same = 0
    first_bad = None
    for i in range(n):
        h = "sha256:" + hashlib.sha256(gen[i]["input"].encode("utf-8")).hexdigest()
        if h == arm[i].get("input"):
            same += 1
        elif first_bad is None:
            first_bad = i
    print(f"{same} of {n} prompts match ({len(gen)} regenerated, {len(arm)} in the arm)")
    if first_bad is not None:
        print(f"first mismatch at item {first_bad}")
    return 0 if same == n and len(gen) == len(arm) else 1


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1], sys.argv[2]))
