# The protocol

What `decodecert judge` reads, what it computes, and the rule it applies at each step. The code is the reference.
The protocol has no version of its own: the package version is the protocol version, the judge prints it in every
report, and any change to a rule below is released as a new version. The two campaigns under `examples/` show every
step on real files, the second with a timestamped plan.

## 1. Input files

An arm is a directory, given to the judge as `--treatment [NAME=]DIR`, `--anchor DIR`, or `--control DIR`. For every
task in `--tasks`, the judge reads two files from each arm. The default tasks, by RULER's names, are `vt`,
`niah_multikey_2`, `niah_multikey_3`, `niah_multivalue`, `cwe`, `fwe`, and `qa_2`. `vt` is variable tracking with one
chain of four hops, and `vt_c2h4` has two chains. `cwe` and `fwe` are word-counting tasks that need attention across
the whole prompt. `qa_2` is multi-hop question answering on natural text.

**`DIR/<task>.jsonl`**, the predictions, in RULER's format, one JSON object per line:

| field | meaning |
|---|---|
| `index` | the item's number in the task file |
| `input` | the prompt. Must be identical across arms, item by item |
| `outputs` | the correct answers for the item, as strings. Must be identical across arms |
| `pred` | the model's output |

The three arms must hold the same items in the same order. Items are paired by position. If the files differ in
length and every `index` is unique, the judge pairs on `index` instead, which lets a truncated screening run be
judged. RULER's needle generators can repeat `index` values within a file, so a duplicated `index` with differing
files is an invalid task.

**`DIR/<task>.jsonl.meta.json`**, the sidecar, which the producer writes to record how the arm was served:

| key | the judge requires |
|---|---|
| `model`, `max_model_len`, `tp`, `device` | identical across the three arms |
| `max_new_tokens`, `dtype`, `prompt_template`, `answer_prefix_appended` | identical across the three arms, where present |
| `kv_served` | present. Different between the three arms, the same across an arm's runs, and equal to the `--arm-kv` value when one is given |
| `engaged_count` | treatment: positive, divisible by `tp`, and equal to layers times `tp` under `--expect-layers`. Full-attention arms: zero or absent |
| `ran_dense_count` | treatment: zero |
| `determinism` | single-run arms: a record of at least 60 items decoded twice in separate processes, all byte-identical. It may name the task it was measured on (`measured_on`), since determinism is a property of the engine under one configuration and a campaign's tasks share that configuration |

Other keys are kept for the record and not read. The sidecar is the producer's attestation. The judge checks that it
is present, consistent across arms and runs, and matches the labels. It cannot check that the producer recorded the
truth, and a verdict rests on that attestation.

`decodecert compact` replaces each prompt with `sha256:<hex>` and reduces path-like sidecar values to file names.
Compacted arms pair with compacted arms only.

An arm with R runs is R directories, comma-separated: `--treatment x=run1,run2,run3`. Every run must hold the same
prompts and the same `kv_served`.

## 2. Scores

Each item is scored in [0, 1]. For most tasks the score is the fraction of the item's correct answers that appear in
the prediction as case-insensitive substrings, RULER's `string_match_all`. For the `qa` tasks, whose correct answers
are alternative spellings of one answer, the score is 1 if any appears, RULER's `string_match_part`. `--metric`
overrides this per campaign and is part of the plan. All arms must be decoded greedily.

An item with several answers earns partial credit, so a five-answer task counts answers, not items: a treatment that
loses one answer on a fifth of the items loses four points. The judge therefore also reports the **all-correct rate**,
the fraction of items on which every answer was found, for each arm. The band and the margin below are defined on
the fractional score.

For item i, d_i is the treatment's score minus the anchor's score. The judge estimates the mean of d_i over the n
items of the task.

## 3. Bounds

The judge resamples the n items with replacement 10,000 times, recomputes the mean of d_i each time, and reads a lower
bound and an upper bound from the resampled means with the BCa method (bias-corrected and accelerated, Efron 1987).
Each bound is one-sided at level 0.025, so the pair is a 95% two-sided interval, the convention of non-inferiority
trials. BCa is used because the d_i are skewed: the treatment can only lose where the anchor succeeded, so many d_i
are zero and the rest mostly negative. Ties at the estimate are counted half, the mid-p convention. The bootstrap is
repeated with five seeds and the bounds averaged. The spread of a bound across seeds is printed when it exceeds 0.005.

With several runs per arm (section 9), the acceleration term comes from the run-averaged differences and the bias term
from the two-stage resamples. That is a hybrid of Efron's method, used because the exact form has no closed
jackknife for the two-stage estimate.

## 4. The verdict for one task

With margin delta, 0.05 by default:

| condition | verdict |
|---|---|
| lower bound > -delta | NON-INFERIOR |
| upper bound < -delta | INFERIOR |
| neither | UNRESOLVED |

UNRESOLVED means the interval contains -delta. More items are the remedy, and taking them is a new campaign with a
new plan: enlarging n after seeing an UNRESOLVED verdict and stopping when the answer becomes NON-INFERIOR is optional
stopping, which inflates the false-pass rate the bounds claim to control. The first campaign's UNRESOLVED verdict is
published, and the second campaign's plan names the larger n before it runs. The point estimate, the mean of d_i, is
reported and does not decide.

NON-INFERIOR means the treatment's loss on the fractional score is bounded by delta at the stated confidence. It does
not mean equality, and a lower bound above zero is not a claim of superiority.

delta is chosen before the campaign and recorded in its plan. It is never changed after a result is seen. A campaign
may pre-register a smaller delta than the default.

## 5. The band

A task can show a loss only if the anchor's accuracy leaves room on both sides. The judge computes a two-sided 90%
interval for the anchor's accuracy on the task (percentile bootstrap, 10,000 resamples, three seeds) and labels the
task:

| anchor accuracy interval | label | enters the verdict |
|---|---|---|
| inside [0.60, 0.90] | IN-BAND | yes |
| entirely above 0.90 | SATURATED | no |
| entirely below 0.60 | FLOOR | no |
| crossing 0.60 or 0.90 | BAND-EDGE | no |

This is a filter on headroom, not a statement about statistical power. Tasks outside the band are still judged and
printed, marked INFORMATIVE. The label depends on the anchor alone. The context length that puts a task in the band is
chosen by running the full-attention arms alone, before any treatment runs. One hundred items per task place the
interval to within about 0.04 on a fractional score and 0.08 on a yes-or-no score. If no task of the required family
(section 8) is in band at any length, the campaign cannot certify.

## 6. The anchor

The anchor is the full-attention arm the treatment must be no worse than. For an engine served through vLLM, the
anchor is the same server with its 8-bit KV cache. The control is the unquantized full-attention arm. On each task
the judge compares them: if the anchor's accuracy is more than delta below the control's, the task is
**inadmissible** and gets no verdict, because the anchor has already lost more than the margin and "no worse than the
anchor" would not bound the treatment's loss against the unquantized arm. The anchor is never replaced by the control
on the judge's own initiative. The report also prints the treatment's lower bound against the control.

When no production anchor exists, `--no-anchor REASON` makes the control the anchor and records the reason.

## 7. Checks on the arms

In certification mode every arm must carry a sidecar, and the judge checks five things:

- **Configuration.** The identity keys of section 1 agree across the arms. A difference confounds the paired
  comparison.
- **Identity.** The anchor and the control served different things, the treatment served something different from
  both, and each arm's runs served the same thing. The report prints what each arm served. This catches a control
  directory passed as the anchor, a full-attention run passed as the treatment, and a run from another configuration
  mixed into a run list. `--arm-kv ARM=VALUE` pins an arm to the value its plan names, and
  `--arm-kv treatment@NAME=VALUE` pins one of several treatments.
- **Engagement.** The treatment's `engaged_count` and `ran_dense_count` meet section 1, and the full-attention arms
  report no engagement. A treatment that silently ran full attention produces d_i = 0 everywhere and would pass every
  task. `--engagement ignore` skips this check for treatments without such a mechanism. A verdict obtained that way
  must say so.
- **Determinism.** A single-run arm carries the determinism record of section 1 (section 9 says why).
- **Pairing.** The arms' prompts and correct answers are identical item by item.

A failed check makes the task invalid. In `--screen` mode the checks print warnings instead.

## 8. The verdict for the campaign

A treatment is CERTIFIABLE when every IN-BAND task is NON-INFERIOR and at least one IN-BAND task matches the required
pattern. Requiring every task to pass is an intersection-union test (Berger 1982): the chance of a false pass stays at
most 2.5% however many tasks there are, so no per-task adjustment is needed. The chance of a true pass falls as tasks
are added, because every one of them must clear its bound. One UNRESOLVED or INFERIOR task blocks the verdict.

The required pattern is `^(vt(_|$)|cwe|fwe)` by default: RULER's variable-tracking family, which needs a chain of hops,
and its word-counting family, which needs attention across the whole prompt. A decode that re-selects keys at every
step can drop one hop of a chain, and a decode that keeps only the keys a recent window attends to cannot count
across the prompt. Needle tasks show neither failure and saturate on most current models inside their context
window.

The judge prints one of four results per treatment:

| result | meaning |
|---|---|
| CERTIFIABLE | every in-band task NON-INFERIOR, a required task among them |
| FAILS | an in-band task is INFERIOR or UNRESOLVED |
| NOT CERTIFIABLE | every in-band task NON-INFERIOR, but no in-band task matches the required pattern |
| NO VERDICT | a requested task could not be judged, for the reasons listed |

A task cannot be judged when its prediction file is missing, when the prompts or answers do not pair, when it has
fewer than 500 items, when a check in section 7 fails, or when the task is inadmissible. The judge then reports no
verdict over the remaining tasks.

The exit code is 0 when every treatment in the call is CERTIFIABLE, 1 otherwise, and any other value means the judge
did not run. Several treatments in one call share the anchor and control and are judged independently.

## 9. Items and runs

Certification requires at least 500 paired items per task. What 500 items can show depends on how often the arms
disagree: on a fractional score where the arms differ on a few percent of items, a true loss of two points is
usually declared non-inferior and a true loss of six points inferior, while on a yes-or-no score where the arms
disagree on a fifth of the items, a truly lossless treatment is declared non-inferior only about four times in five
and losses between two and ten points are usually UNRESOLVED. A plan should state the expected disagreement rate and
choose n from it. `--screen` lifts the floor and turns the checks of section 7 into warnings, for development. Its
output is labeled SCREEN and is not a certification.

With one run per arm, the bootstrap assumes the engine gives the same output for the same input every time. The
producer must show this: decode at least 60 items again in a separate process and record whether every output was
byte-identical. Twelve items are not enough, because an engine that changes one output in twenty passes a twelve-item
check about half the time. Batching is allowed if the outputs still pass. Any difference means the engine is not
deterministic for this purpose.

For such an engine, give R run directories per arm. The judge then estimates the mean over items of the difference of
run-averaged scores, resampling items and, within each item, runs, so run-to-run variance enters the bounds.
Certification requires R of at least 2 on the treatment and on the active anchor, which is the control when the
anchor is absent. The report prints each arm's run-to-run standard deviation of an item's score. When that
deviation is small against the item-to-item spread, as it was in the example, the runs add little to the bound and
R = 2 suffices.

## 10. The plan

Before any treatment arm runs, the plan records the margin, the band, the item count, the context length, the tasks,
the required pattern, the metric, the prompt template, each treatment's settings, the number of runs, and the
expected disagreement rate. Before the first treatment run, the plan is timestamped by a party other than its
author and the proof is committed beside it: an RFC 3161 reply from a public timestamp authority (`PLAN.md.tsr`,
issued in a second and verifiable offline with the authority's certificates) and an OpenTimestamps proof anchored in
the Bitcoin blockchain (`PLAN.md.ots`, final after a few hours and verifiable with no trusted party). Either alone
shows a third party that the plan predates the result. Both are used because they fail independently.

No treatment is added after a verdict has been seen. A campaign that wants several settings of one method names them
all in the plan, as a ladder with its stopping rule, before any of them runs. Adding a harsher setting after an
easier one passed, and stopping at the last one that passed, selects the operating point on the outcome and is not
a certification of it.

## 11. Reading the output

One row per task:

```
task  anc  n  treat  anchor  control  delta(t-a)  LCB  UCB  gap  band  verdict
```

`anc` is the anchor used, `anchor` or `control`. `treat`, `anchor`, and `control` are mean fractional scores.
`delta(t-a)` is the mean of d_i. `LCB` and `UCB` are the bounds of section 3. `gap` is the control's accuracy minus
the anchor's. `band` is the label of section 5. Below each row: the all-correct rates of the three arms, the
treatment's lower bound against the control, the arms' `kv_served` values, the run-to-run spread when R is above 1,
and any BLOCKING reason. `--json PATH` writes the same per-task fields, the blocking reasons, the exit code, and the
judge's version.

## 12. What a verdict states

CERTIFIABLE states: on every in-band task, the treatment's mean fractional score was no more than delta below the
anchor's, with one-sided 0.025 bounds, and the arms' records were consistent with their labels and with one
configuration. It is a statement about the tasks, the context length, the prompt template, the prompt layout, and the
generation length that were run, and about nothing else. The two example campaigns show how narrow that is: the same
compression method on the same task was non-inferior when the question was in its observation window and inferior
by 10 to 36 points when the cache was compressed before the question. RULER's answers are a few tokens long, so the verdict says nothing about long
generations, where errors of an approximate decode can compound. The judge says certifiable. The operator certifies
by publishing the plan, the arms, and the judge's output, and the publication names the margin, the band, the
in-band and other tasks, the item count, the bounds, the all-correct rates, the judge's version, and whether
`--no-anchor` or `--engagement ignore` was used.

A string-match score does not see changes in the distribution of outputs that do not change which answers appear. A
teacher-forced comparison of the treatment's and the reference's next-token distributions on the same items, with a
pre-registered bound on their divergence, is recommended beside the verdict for treatments that change every token's
computation.

## References

- B. Efron. Better bootstrap confidence intervals. *Journal of the American Statistical Association* 82 (1987),
  171-185.
- R. L. Berger. Multiparameter hypothesis testing and acceptance sampling. *Technometrics* 24 (1982), 295-300.
- C.-P. Hsieh et al. RULER: What's the real context size of your long-context language models? *COLM* 2024.
- U.S. Food and Drug Administration. Non-inferiority clinical trials to establish effectiveness: guidance for
  industry. 2016.
