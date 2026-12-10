"""The judge: paired non-inferiority of an approximate decode against a full-attention reference, task by task.

Vocabulary (three arms, each a directory of <task>.jsonl prediction files, see docs/PROTOCOL.md section 1):

  treatment  the decode under test (a sparse-KV, quantized, evicted or otherwise approximate decode)
  anchor     the production full-attention arm the treatment must be no worse than (for example full attention with an
             8-bit KV cache)
  control    the unquantized full-attention arm (for example bf16). It stands in for the anchor only under --no-anchor

Estimand (per task)  d_i = score(treatment, item i) - score(anchor, item i), items paired by position.
Test                 BCa bootstrap bounds on mean(d_i), one-sided at ALPHA each (the pair is a 95% two-sided
                     interval): N_BOOT resamples of the items, averaged over BOOT_SEEDS seeds, ties at the estimate
                     counted half.
Decision             NON-INFERIOR  <=> lower bound > -delta
                     INFERIOR      <=> upper bound < -delta
                     UNRESOLVED    otherwise (more items).
Margin               delta = 5 accuracy points by default, on the fractional score. Pre-register it and never tune it
                     to a result. The all-correct rate (every answer found) is reported beside it.
Band                 a task is IN-BAND when a two-sided 90% percentile-bootstrap interval for the anchor's accuracy
                     lies inside [BAND_LO, BAND_HI]. Above the band the task is SATURATED, below it FLOOR, straddling an
                     edge BAND-EDGE. Only IN-BAND tasks enter the verdict. The rest are reported. This is a filter on
                     headroom, not a statement about statistical power.
Anchor               a task whose anchor is more than delta below the control is inadmissible and gets no verdict.
                     The anchor is never replaced on the judge's initiative. The bound against the control is also
                     reported.
Verdict              the intersection over every IN-BAND task (an intersection-union test: the false-pass rate stays
                     at most ALPHA with no multiplicity correction), and at least one IN-BAND task must match the
                     required pattern (by default RULER's variable-tracking and word-counting families). A task that
                     could not be judged yields NO VERDICT, never a verdict over the remaining tasks.
Runs                 every arm may be R runs (a list of directories). With R = 1 the bootstrap resamples items only,
                     which is justified only when the engine is deterministic run to run, so a single-run arm must
                     carry a determinism record of at least MIN_DET_ITEMS byte-identical re-decodes. With R > 1 a
                     two-stage bootstrap resamples items and, within each item, runs, so run-to-run variance enters the
                     bound. Certification then needs R >= 2 on the treatment and on the active anchor.

Why BCa: RULER scores an item as a fraction in [0, 1] (the fraction of correct answers found), so d_i is a bounded
variable native to a mean-difference bootstrap, and its distribution is skewed because the treatment can only lose
where the anchor succeeded. BCa corrects the bounds for that skew.
"""
import itertools
import json
import os
import random
import re
from statistics import NormalDist

_Z = NormalDist()

# Pre-registered constants. Change them before a campaign, in writing, never after seeing a result.
DELTA = 0.05                    # non-inferiority margin, absolute accuracy
ALPHA = 0.025                   # one-sided level of each bound (the pair is a 95% two-sided interval)
BAND_LO, BAND_HI = 0.60, 0.90   # anchor-accuracy band: a task votes only when the anchor's interval lies inside
MIN_N_CERT = 500                # paired items per task for a certification verdict
MIN_DET_ITEMS = 60              # items a single-run arm's determinism record must cover, all byte-identical
N_BOOT = 10000
BOOT_SEEDS = (0, 1, 2, 3, 4)
CORE_TASKS = ["vt", "niah_multikey_2", "niah_multikey_3", "niah_multivalue", "cwe", "fwe", "qa_2"]   # RULER keys
DEFAULT_REQUIRED = r"^(vt(_|$)|cwe|fwe)"   # an in-band task matching this must be in the verdict


def task_metric(task, metric="auto"):
    """RULER scores qa tasks with string_match_part (any alias counts) and everything else with string_match_all."""
    if metric != "auto":
        return metric
    return "part" if task.startswith("qa") else "all"

# A note on the required family. A decode that re-selects which keys to read at every step can lose one hop of a
# multi-hop chain that single-hop retrieval would never miss. The needle-in-a-haystack family cannot exercise that
# failure, so a verdict built only on it says nothing about the capability most at risk. Hence the requirement.


def matches_required(task, pattern=DEFAULT_REQUIRED):
    return re.search(pattern, task) is not None


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def score_item(pred, refs, metric="all"):
    """Per-item score in [0, 1], mirroring RULER's evaluate.py. `all` is the fraction of the correct answers present
    (string_match_all), `part` is any correct answer present (string_match_part). Case-insensitive substring."""
    if not refs:
        return 0.0
    p = (pred or "").lower()
    hits = [1.0 if str(r).lower() in p else 0.0 for r in refs]
    return (sum(hits) / len(hits)) if metric == "all" else max(hits)


def pair_rows(Lr, Ar, Cr, where):
    """Pair the three arms item by item -> [(label, (treatment_row, anchor_row, control_row))].

    Pairing is BY POSITION. RULER's `index` field is not unique (its needle generators number items per draw), so a
    join on `index` silently drops duplicated items. Arms written in the same deterministic order pair by position,
    and the per-item `input` equality check in the caller is the firewall. Arms whose indices are all unique may still
    be joined on `index` when their sequences differ (a truncated screening run). Duplicated indices with a
    different order or length cannot be paired and raise."""
    Li, Ai, Ci = [r["index"] for r in Lr], [r["index"] for r in Ar], [r["index"] for r in Cr]
    if Li and Li == Ai == Ci:
        return [(Li[k], (Lr[k], Ar[k], Cr[k])) for k in range(len(Lr))]
    uniq = all(len(set(x)) == len(x) for x in (Li, Ai, Ci))
    if not uniq:
        raise ValueError(f"INVALID: arms differ in length/order ({len(Lr)}/{len(Ar)}/{len(Cr)} rows) and carry "
                         f"duplicated `index` values, so items cannot be paired ({where})")
    L = {r["index"]: r for r in Lr}; A = {r["index"]: r for r in Ar}; C = {r["index"]: r for r in Cr}
    ids = sorted(set(L) & set(A) & set(C))
    if not ids:
        raise ValueError(f"INVALID: no common indices across treatment/anchor/control ({where})")
    return [(i, (L[i], A[i], C[i])) for i in ids]


def paired_scores(treat_path, anc_path, ctl_path, metric="all"):
    """-> (d_vs_anchor, d_vs_control, s_treat, s_anchor, s_control), per-item vectors. Asserts identical `input`
    across the three files (the pairing firewall). Serving-config identity is checked separately."""
    Lr, Ar, Cr = read_jsonl(treat_path), read_jsonl(anc_path), read_jsonl(ctl_path)
    triples = pair_rows(Lr, Ar, Cr, treat_path)
    d_anc, d_ctl, s_t, s_a, s_c = [], [], [], [], []
    for i, (li, ai, ci) in triples:
        if not (li.get("input") == ai.get("input") == ci.get("input")):
            raise ValueError(f"INVALID: input mismatch at index {i} in {treat_path}, pairing broken "
                             f"(different context length or tokenizer?)")
        if not (li.get("outputs") == ai.get("outputs") == ci.get("outputs")):
            raise ValueError(f"INVALID: the correct answers differ between arms at index {i} in {treat_path}")
        refs = li.get("outputs")
        st = score_item(li.get("pred", ""), refs, metric)
        sa = score_item(ai.get("pred", ""), refs, metric)
        sc = score_item(ci.get("pred", ""), refs, metric)
        s_t.append(st); s_a.append(sa); s_c.append(sc)
        d_anc.append(st - sa); d_ctl.append(st - sc)
    return d_anc, d_ctl, s_t, s_a, s_c


def paired_scores_runs(treat_paths, anc_paths, ctl_paths, metric="all"):
    """R > 1: per-item, per-run score matrices -> (S_treat[i][r], S_anchor[i][r], S_control[i][r]). Every run of
    every arm is paired by position against run 1 of the treatment, and `input` equality is asserted across all
    files, so a run from a different prompt set cannot be mixed in."""
    runs = {"treat": [read_jsonl(p) for p in treat_paths],
            "anc": [read_jsonl(p) for p in anc_paths],
            "ctl": [read_jsonl(p) for p in ctl_paths]}
    ref = runs["treat"][0]
    S = {arm: [[None] * len(runs[arm]) for _ in ref] for arm in runs}
    for arm in runs:
        for r, rows in enumerate(runs[arm]):
            pairs = pair_rows(ref, rows, rows, treat_paths[0])
            if len(pairs) != len(ref):
                raise ValueError(f"INVALID: run {r + 1} of {arm} pairs {len(pairs)} of {len(ref)} items")
            for i, (_lbl, (li, row, _)) in enumerate(pairs):
                if li.get("input") != row.get("input"):
                    raise ValueError(f"INVALID: input mismatch at item {i} in run {r + 1} of {arm}, pairing broken")
                if li.get("outputs") != row.get("outputs"):
                    raise ValueError(f"INVALID: the correct answers differ at item {i} in run {r + 1} of {arm}")
                S[arm][i][r] = score_item(row.get("pred", ""), li.get("outputs"), metric)
    return S["treat"], S["anc"], S["ctl"]


def _run_mean(rows):
    return [sum(r) / len(r) for r in rows]


def _draw_table(t_i, a_i):
    """All equally likely (treatment mean of R draws - anchor mean of R draws) values for one item under
    with-replacement resampling of runs. Exact for the two-stage scheme, so each replicate needs one draw per
    item. R^R entries per arm (R = 3 gives 729 products). Beyond R = 4 the caller draws directly."""
    Rt, Ra = len(t_i), len(a_i)
    tm = [sum(t_i[j] for j in t) / Rt for t in itertools.product(range(Rt), repeat=Rt)]
    am = [sum(a_i[j] for j in t) / Ra for t in itertools.product(range(Ra), repeat=Ra)]
    return [x - y for x in tm for y in am]


def _accel(d):
    """BCa acceleration from the jackknife skewness of mean(d), deterministic in d."""
    n = len(d); tot = sum(d)
    jack = [(tot - d[i]) / (n - 1) for i in range(n)]
    jbar = sum(jack) / n
    num = sum((jbar - j) ** 3 for j in jack)
    den = 6.0 * (sum((jbar - j) ** 2 for j in jack) ** 1.5)
    return num / den if den != 0 else 0.0


def _bca_from_reps(reps, mean_hat, a, alpha, n_boot):
    reps.sort()
    below = sum(1 for r in reps if r < mean_hat) + 0.5 * sum(1 for r in reps if r == mean_hat)   # mid-p for ties
    frac = min(max(below / n_boot, 1.0 / n_boot), 1.0 - 1.0 / n_boot)
    z0 = _Z.inv_cdf(frac)

    def adj(z):
        denom = 1.0 - a * (z0 + z)
        p = _Z.cdf(z0 + (z0 + z) / denom) if denom != 0 else _Z.cdf(z)
        return min(max(p, 0.0), 1.0)
    lcb = reps[min(int(adj(_Z.inv_cdf(alpha)) * n_boot), n_boot - 1)]
    ucb = reps[min(int(adj(_Z.inv_cdf(1.0 - alpha)) * n_boot), n_boot - 1)]
    return lcb, ucb


def bca_bounds(d, n_boot=N_BOOT, alpha=ALPHA, seeds=BOOT_SEEDS):
    """One-sided BCa lower (at alpha) and upper (at 1 - alpha) bounds for mean(d), each averaged over `seeds`.
    Returns (mean_hat, lcb, ucb, mc_spread). Both bounds are needed for a valid partition: NON-INFERIOR needs the
    lower bound, INFERIOR the upper. A point estimate decides nothing."""
    n = len(d); mean_hat = sum(d) / n
    if n < 2 or all(x == d[0] for x in d):
        return mean_hat, mean_hat, mean_hat, 0.0
    a = _accel(d)
    lcbs, ucbs = [], []
    for sd in seeds:
        rng = random.Random(sd)
        reps = [sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot)]
        lcb, ucb = _bca_from_reps(reps, mean_hat, a, alpha, n_boot)
        lcbs.append(lcb); ucbs.append(ucb)
    lcb = sum(lcbs) / len(lcbs); ucb = sum(ucbs) / len(ucbs)
    return mean_hat, lcb, ucb, max(max(lcbs) - min(lcbs), max(ucbs) - min(ucbs))


def bca_bounds_two_stage(S_t, S_a, n_boot=N_BOOT, alpha=ALPHA, seeds=BOOT_SEEDS):
    """Two-stage (item x run) BCa bounds for E_i[mean_r treatment - mean_r anchor]. The point estimate and the
    acceleration come from the per-item run-averaged differences, the bias term from the two-stage replicates.
    Returns (mean_hat, lcb, ucb, mc_spread) like `bca_bounds`."""
    n = len(S_t)
    d_bar = [a - b for a, b in zip(_run_mean(S_t), _run_mean(S_a))]
    mean_hat = sum(d_bar) / n
    Rt, Ra = len(S_t[0]), len(S_a[0])
    if n < 2:
        return mean_hat, mean_hat, mean_hat, 0.0
    small = max(Rt, Ra) <= 4
    tables = [_draw_table(S_t[i], S_a[i]) for i in range(n)] if small else None
    a = _accel(d_bar)
    lcbs, ucbs = [], []
    for sd in seeds:
        rng = random.Random(sd)
        reps = []
        for _ in range(n_boot):
            tot = 0.0
            for _k in range(n):
                i = rng.randrange(n)
                if small:
                    t = tables[i]; tot += t[rng.randrange(len(t))]
                else:
                    tot += (sum(S_t[i][rng.randrange(Rt)] for _ in range(Rt)) / Rt
                            - sum(S_a[i][rng.randrange(Ra)] for _ in range(Ra)) / Ra)
            reps.append(tot / n)
        if reps and min(reps) == max(reps):
            return mean_hat, mean_hat, mean_hat, 0.0
        lcb, ucb = _bca_from_reps(reps, mean_hat, a, alpha, n_boot)
        lcbs.append(lcb); ucbs.append(ucb)
    lcb = sum(lcbs) / len(lcbs); ucb = sum(ucbs) / len(ucbs)
    return mean_hat, lcb, ucb, max(max(lcbs) - min(lcbs), max(ucbs) - min(ucbs))


def run_spread(S):
    """Mean within-item run-to-run standard deviation of the score (0 for a deterministic engine)."""
    out = []
    for r in S:
        if len(r) < 2:
            return 0.0
        m = sum(r) / len(r); out.append((sum((x - m) ** 2 for x in r) / (len(r) - 1)) ** 0.5)
    return sum(out) / len(out)


def mean_ci(x, n_boot=N_BOOT, alpha=0.05, seeds=(0, 1, 2)):
    """Two-sided (1 - 2 alpha) percentile-bootstrap interval for mean(x), averaged over seeds. Used for the
    band: a task is gated only if the whole interval for the active anchor's accuracy lies in the band. A point
    cut would flip IN-BAND and SATURATED on noise near the band's edge."""
    n = len(x); m = sum(x) / n
    if n < 2 or all(v == x[0] for v in x):
        return m, m
    los, his = [], []
    for sd in seeds:
        rng = random.Random(1000 + sd)
        reps = sorted(sum(x[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
        los.append(reps[int(alpha * n_boot)])
        his.append(reps[min(int((1.0 - alpha) * n_boot), n_boot - 1)])
    return sum(los) / len(los), sum(his) / len(his)


def read_meta(pred_path):
    """The serving-record sidecar `<pred>.meta.json`, or {} if absent (docs/PROTOCOL.md section 1)."""
    try:
        with open(pred_path + ".meta.json") as f:
            return json.load(f)
    except Exception:
        return {}


IDENTITY_KEYS = ("model", "max_model_len", "tp", "device", "max_new_tokens", "dtype", "answer_prefix_appended",
                 "prompt_template")   # compared where present in any arm


def provenance_status(treat_path, anc_path, ctl_path):
    """(kind, message), kind in {'OK', 'UNVERIFIED', 'MISMATCH'}. The three arms must have been served under the
    same model, context length, parallelism and device: a full-attention anchor decoded under a different configuration
    confounds the paired difference. Every differing key is reported, not the first."""
    ms = [read_meta(treat_path), read_meta(anc_path), read_meta(ctl_path)]
    if not all(ms):
        return "UNVERIFIED", "provenance UNVERIFIED (no .meta.json sidecars, so the arms cannot be confirmed to share a configuration)"
    diffs = []
    for k in IDENTITY_KEYS:
        if not any(k in m for m in ms):
            continue
        vals = {str(m.get(k)) for m in ms}
        if len(vals) > 1:
            diffs.append(f"{k}={sorted(vals)}")
    if diffs:
        return "MISMATCH", f"provenance MISMATCH: {', '.join(diffs)}. The paired difference is confounded"
    return "OK", ""


def identity_status(treat_paths, anc_paths, ctl_paths, no_anchor=False):
    """Automatic identity checks from the sidecars alone -> (ok, messages, served).

    `served` maps arm -> the kv_served value of its run 1. The checks need no expected values:
      - every run of every arm carries kv_served, and all runs of one arm carry the same value,
      - the anchor and the control served different things (unless --no-anchor made them one arm),
      - the treatment served something different from both full-attention arms.
    The judge cannot know what the right values are. That is what the plan records and what --arm-kv may pin.
    These checks catch the directory mix-ups: a control passed as the anchor, a full-attention run passed as the
    treatment, a run from another configuration mixed into a run list."""
    msgs, served = [], {}
    arms = [("treatment", treat_paths), ("control", ctl_paths)]
    if not no_anchor:
        arms.append(("anchor", anc_paths))
    for arm, paths in arms:
        vals = []
        for p in paths:
            m = read_meta(p)
            vals.append(None if not m or m.get("kv_served") is None else str(m.get("kv_served")))
        if any(v is None for v in vals):
            msgs.append(f"{arm}: a run has no kv_served in its sidecar, so what it served is unknown")
            continue
        if len(set(vals)) > 1:
            msgs.append(f"{arm}: its runs served different things ({sorted(set(vals))}), so they are not one arm")
            continue
        served[arm] = vals[0]
    if "anchor" in served and "control" in served and served["anchor"] == served["control"]:
        msgs.append(f"anchor and control both served {served['anchor']!r}. The anchor is not a different arm "
                    f"(was the control directory passed as --anchor?)")
    for arm in ("anchor", "control"):
        if "treatment" in served and arm in served and served["treatment"] == served[arm]:
            msgs.append(f"treatment and {arm} both served {served['treatment']!r}. The treatment is not a "
                        f"different arm from the {arm}")
    return (not msgs), msgs, served


def arm_status(treat_path, anc_path, ctl_path, no_anchor=False, expect_layers=None, arm_kv=None,
               engagement="require"):
    """(ok, messages): each pinned arm served what --arm-kv says, and only the treatment engaged its mechanism.

    `arm_kv` maps arm name -> the `kv_served` value its sidecar must carry (for example
    {'treatment': 'my_kv_dtype', 'anchor': 'fp8', 'control': 'auto'}). Arms not named are not pinned. The
    automatic checks that need no expected values are in `identity_status`.
    `engagement='require'` demands the treatment sidecar's `engaged_count` be positive and `ran_dense_count` zero,
    and that full-attention arms report no engagement. A treatment that silently ran full attention gives d = 0 on every task, the
    strongest possible false pass, so this is on by default."""
    arm_kv = arm_kv or {}
    msgs = []
    roles = [("treatment", treat_path), ("control", ctl_path)]
    if not no_anchor:
        roles.append(("anchor", anc_path))
    for arm, path in roles:
        m = read_meta(path)
        if not m:
            msgs.append(f"{arm}: no sidecar, arm identity unverifiable")
            continue
        if arm in arm_kv:
            kv = str(m.get("kv_served"))
            if kv != arm_kv[arm]:
                msgs.append(f"{arm}: kv_served={kv!r}, expected {arm_kv[arm]!r}. This arm is NOT what it is labeled")
        if engagement != "require":
            continue
        eng = m.get("engaged_count"); dense = int(m.get("ran_dense_count", 0) or 0); tp = int(m.get("tp", 1) or 1)
        if arm == "treatment":
            if eng is None:
                msgs.append(f"{arm}: sidecar carries no engaged_count, so the arm cannot show it ran the treatment "
                            f"(record it, or pass --engagement ignore with a reason)")
                continue
            eng = int(eng)
            if eng <= 0:
                msgs.append(f"{arm}: engaged_count={eng}. The treatment never engaged, and a full-attention arm gives d = 0 "
                            f"and would pass every task")
            if dense > 0:
                msgs.append(f"{arm}: ran_dense_count={dense}. The arm fell back to full attention on some steps")
            if eng > 0 and tp > 0:
                if eng % tp:
                    msgs.append(f"{arm}: engaged_count={eng} is not divisible by tp={tp}, so per-rank coverage is ragged")
                elif expect_layers and eng != expect_layers * tp:
                    msgs.append(f"{arm}: engaged_count={eng} != n_layers x tp = {expect_layers} x {tp} = "
                                f"{expect_layers * tp}. The treatment did not own every layer on every rank")
        elif eng is not None and int(eng) > 0:
            msgs.append(f"{arm}: engaged_count={eng}. A full-attention arm reports treatment engagement")
    return (not msgs), msgs


def gate_task(task, treat_path, anc_path, ctl_path, metric="all", delta=DELTA, no_anchor=False):
    """Verdict for one (treatment, task): the band label from the anchor's interval, the bounds against the anchor
    and against the control, the all-correct rates, and the three-way partition. Each path may be a list of R run
    files. `no_anchor=True` means no production anchor exists and the control is the anchor. A task whose anchor is
    more than delta below the control is marked inadmissible and gets no verdict."""
    if no_anchor:
        anc_path = ctl_path
    _T = treat_path if isinstance(treat_path, (list, tuple)) else [treat_path]
    _A = anc_path if isinstance(anc_path, (list, tuple)) else [anc_path]
    _C = ctl_path if isinstance(ctl_path, (list, tuple)) else [ctl_path]
    multi = max(len(_T), len(_A), len(_C)) > 1
    if multi:
        S_t, S_a, S_c = paired_scores_runs(_T, _A, _C, metric)
        s_t, s_a, s_c = _run_mean(S_t), _run_mean(S_a), _run_mean(S_c)
        d_anc = [a - b for a, b in zip(s_t, s_a)]; d_ctl = [a - b for a, b in zip(s_t, s_c)]
    else:
        d_anc, d_ctl, s_t, s_a, s_c = paired_scores(_T[0], _A[0], _C[0], metric)
        S_t = S_a = S_c = None
    n = len(s_t)
    acc_t = sum(s_t) / n; acc_a = sum(s_a) / n; acc_c = sum(s_c) / n
    strict = dict(treat=sum(1 for x in s_t if x >= 1.0) / n, anc=sum(1 for x in s_a if x >= 1.0) / n,
                  ctl=sum(1 for x in s_c if x >= 1.0) / n)       # all-correct rate, the strict per-item view
    anchor_name = "control" if no_anchor else "anchor"
    acc_lo, acc_hi = mean_ci(s_a)
    if acc_lo >= BAND_LO and acc_hi <= BAND_HI:
        band = "IN-BAND"
    elif acc_hi < BAND_LO:
        band = "FLOOR"
    elif acc_lo > BAND_HI:
        band = "SATURATED"
    else:
        band = "BAND-EDGE"
    if multi:
        mean_d, lcb, ucb, mc = bca_bounds_two_stage(S_t, S_a)
        lcb_ctl = bca_bounds_two_stage(S_t, S_c)[1] if not no_anchor else lcb
    else:
        mean_d, lcb, ucb, mc = bca_bounds(d_anc)
        lcb_ctl = bca_bounds(d_ctl)[1] if not no_anchor else lcb
    if lcb > -delta:
        verdict = "NON-INFERIOR"
    elif ucb < -delta:
        verdict = "INFERIOR"
    else:
        verdict = "UNRESOLVED"
    gap = max(0.0, acc_c - acc_a)          # the anchor's own loss against the control
    inadmissible = (not no_anchor) and gap > delta
    runs = dict(treat=len(_T), anc=len(_A), ctl=len(_C))
    spread = dict(treat=run_spread(S_t), anc=run_spread(S_a), ctl=run_spread(S_c)) if multi else None
    return dict(task=task, n=n, anchor=anchor_name, acc_treat=acc_t, acc_anc=acc_a, acc_ctl=acc_c, strict=strict,
                band=band, mean_d=mean_d, lcb=lcb, ucb=ucb, lcb_ctl=lcb_ctl, mc=mc, gap=gap,
                inadmissible=inadmissible, verdict=verdict, runs=runs, spread=spread, multi=multi)


def determinism_status(path):
    """(ok, message) for a single-run arm: its sidecar must record a determinism check of at least MIN_DET_ITEMS
    items, all byte-identical. Without that record, one run has no basis for an item-only bootstrap."""
    m = read_meta(path)
    det = m.get("determinism") if m else None
    if not det:
        return False, (f"single run without a determinism record ({os.path.basename(os.path.dirname(path)) or path}). "
                       f"Record a re-decode of at least {MIN_DET_ITEMS} items, or give several runs")
    items, ident = int(det.get("items", 0)), bool(det.get("byte_identical", False))
    if items < MIN_DET_ITEMS or not ident:
        return False, (f"determinism record: {det.get('identical', '?')}/{items} items identical, need at least "
                       f"{MIN_DET_ITEMS} and all identical for a single run. Give several runs instead")
    return True, ""


def task_files(dirs, task):
    return [os.path.join(d, f"{task}.jsonl") for d in dirs]
