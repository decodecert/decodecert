# Example campaigns

| campaign | model | task | treatments | verdicts |
|---|---|---|---|---|
| [kvpress_qwen2.5-7b_vt_c2h4_30k/](kvpress_qwen2.5-7b_vt_c2h4_30k/) | Qwen2.5-7B-Instruct, transformers | vt_c2h4 at 30K, 500 items | SnapKV 0.5, StreamingLLM 0.5, SnapKV 0.9 (kvpress), compressed with the question in the prompt | NON-INFERIOR, INFERIOR, NON-INFERIOR |
| [kvpress_qwen2.5-7b_vt_c2h4_30k_prequestion/](kvpress_qwen2.5-7b_vt_c2h4_30k_prequestion/) | same | same | SnapKV 0.5 and 0.9, compressed before the question | INFERIOR, INFERIOR |

Each campaign directory holds its pre-registered plan, every arm's prediction files with prompts replaced by their
SHA-256, the sidecar records, and the judge's output. The second campaign's plan carries timestamp proofs beside it.
The CI workflow re-judges every campaign on every push. Read together, the two campaigns certify two different treatments
of one method: SnapKV compressed with the question in the prompt is non-inferior on this task, and SnapKV compressed
before the question is inferior. When compression happens relative to the question is part of the treatment.
