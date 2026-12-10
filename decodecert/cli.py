"""Command line: `decodecert judge` (the verdict) and `decodecert compact` (shareable evidence)."""
import argparse
import json
import os
import sys

from . import gate as g
from . import __version__
from .compact import compact_dir


def _split(s):
    return [x for x in (s or "").split(",") if x]


def judge(argv=None):
    ap = argparse.ArgumentParser(prog="decodecert judge", description=(
        "Paired non-inferiority of a treatment decode against a full-attention anchor, per task, with an intersection-union "
        "verdict over every in-band task. Exit 0: every treatment certifiable. Exit 1: not. Any other code: the tool did not run."))
    ap.add_argument("--treatment", action="append", default=[], metavar="[NAME=]DIR[,DIR...]", required=True,
                    help="the decode under test. The name labels its block in the output and defaults to the "
                         "directory's last component. Repeatable: several treatments are judged against the same "
                         "anchor and control in one call. Several dirs = R runs of the same arm")
    ap.add_argument("--anchor", default=None, metavar="DIR[,DIR...]",
                    help="the production full-attention arm (for example full attention with an 8-bit KV cache). Omit only "
                         "with --no-anchor")
    ap.add_argument("--no-anchor", metavar="REASON", default=None,
                    help="no production anchor exists for this model (not merely a degenerate one): the control "
                         "becomes the anchor and the report says so. Do NOT instead pass the control dir as "
                         "--anchor, which records a control run under the anchor's name.")
    ap.add_argument("--control", required=True, metavar="DIR[,DIR...]",
                    help="the unquantized full-attention arm (for example bf16): checks the anchor and replaces it when "
                         "the anchor is degenerate or absent")
    ap.add_argument("--tasks", default=",".join(g.CORE_TASKS),
                    help=f"comma-separated task names (<task>.jsonl). Default: {','.join(g.CORE_TASKS)}")
    ap.add_argument("--required", default=g.DEFAULT_REQUIRED, metavar="REGEX",
                    help="at least one in-band task matching this must be in the verdict (default: RULER's "
                         "variable-tracking and aggregation families, vt, cwe, fwe). '' disables")
    ap.add_argument("--metric", choices=["auto", "all", "part"], default="auto",
                    help="all = fraction of the correct answers found, part = any correct answer found. auto "
                         "(default) = part for qa tasks, all for the rest, as RULER scores them")
    ap.add_argument("--delta", type=float, default=g.DELTA, help="non-inferiority margin, absolute accuracy. "
                                                                 "pre-register it, never tune it")
    ap.add_argument("--min-n", type=int, default=g.MIN_N_CERT,
                    help=f"paired items per task required for a certification. Default: {g.MIN_N_CERT}")
    ap.add_argument("--screen", action="store_true",
                    help="a SCREENING run, not a certification: the n floor, provenance and arm identity become "
                         "warnings. The banner says SCREEN and the result must never be quoted as a certification.")
    ap.add_argument("--arm-kv", action="append", default=[], metavar="ARM=VALUE",
                    help="optional pin: the `kv_served` value an arm's sidecar must carry, ARM in "
                         "treatment|anchor|control, or treatment@NAME for one named treatment (repeatable). Without "
                         "pins the judge still requires the three arms to have served different things and each "
                         "arm's runs the same thing, and prints what each arm served")
    ap.add_argument("--engagement", choices=["require", "ignore"], default="require",
                    help="require (default): the treatment sidecar must show engaged_count > 0 and "
                         "ran_dense_count = 0, full-attention arms none. ignore: skip, for treatments with no such mechanism")
    ap.add_argument("--expect-layers", type=int, default=None,
                    help="the model's attention-layer count. Asserts engaged_count == layers x tp on the treatment")
    ap.add_argument("--json", default=None, metavar="PATH", help="also write the per-task results as JSON")
    a = ap.parse_args(argv)
    if not a.anchor and not a.no_anchor:
        ap.error("--anchor is required unless --no-anchor REASON is given")
    arm_kv, arm_kv_named = {}, {}
    for spec in a.arm_kv:
        arm, _, val = spec.partition("=")
        if arm.startswith("treatment@") and val:
            arm_kv_named[arm[len("treatment@"):]] = val
        elif arm in ("treatment", "anchor", "control") and val:
            arm_kv[arm] = val
        else:
            ap.error(f"--arm-kv expects treatment|anchor|control|treatment@NAME=VALUE, got {spec!r}")
    tasks = [t.strip() for t in a.tasks.split(",") if t.strip()]
    required = a.required or None

    print(f"\ndecodecert {__version__}: paired non-inferiority (delta = {a.delta:.2f} = {a.delta * 100:.0f} points, BCa bootstrap, "
          f"n_boot = {g.N_BOOT} x {len(g.BOOT_SEEDS)} seeds, one-sided {g.ALPHA} per bound, metric = {a.metric})")
    if a.no_anchor:
        print(f"  ANCHOR = control: no production anchor exists here, not a degenerate one: {a.no_anchor}")
        print(f"  (no anchor-vs-control gap applies, since there is no anchor arm to have lost anything)")
    else:
        print(f"  anchor = the production full-attention arm. Band "
              f"[{g.BAND_LO:.2f}, {g.BAND_HI:.2f}] on an interval, not a point")
    print(f"  NON-INFERIOR <=> LCB > -delta. INFERIOR <=> UCB < -delta. Otherwise UNRESOLVED."
          + ("" if a.no_anchor else " A task whose anchor is more than delta below the control gets no verdict."))
    if a.screen:
        print(f"  SCREEN MODE: n >= {a.min_n}, provenance and arm identity are warnings, not blockers. A screen is "
              f"not a certification and must never be quoted as one.\n")
    else:
        print(f"  CERT MODE: n >= {a.min_n} per task, verified provenance, and each arm shown to be what it is "
              f"labeled (--screen relaxes).\n")

    overall_rc = 0
    results = {}
    ctldirs = _split(a.control)
    ancdirs = ctldirs if a.no_anchor else _split(a.anchor)
    def _name_dirs(spec):
        if "=" in spec:
            return spec.split("=", 1)
        first = _split(spec)[0].rstrip("/")
        return os.path.basename(first) or first, spec

    for name, treatdir in (_name_dirs(spec) for spec in a.treatment):
        print(f"== treatment: {name} ==")
        kv_here = dict(arm_kv)
        if name in arm_kv_named:
            kv_here["treatment"] = arm_kv_named[name]
        print(f"  {'task':22s} {'anc':7s} {'n':>5s} {'treat':>6s} {'anchor':>6s} {'control':>7s} {'delta(t-a)':>10s} "
              f"{'LCB':>7s} {'UCB':>7s} {'gap':>6s} {'band':>9s}   verdict")
        treatdirs = _split(treatdir)
        inband, inband_required, task_ns, invalid, cal_flag, rows = [], [], [], [], False, []
        for t in tasks:
            tps, cps, aps = g.task_files(treatdirs, t), g.task_files(ctldirs, t), g.task_files(ancdirs, t)
            if not all(os.path.exists(x) for x in tps + aps + cps):
                print(f"  {t:22s} MISSING prediction file, so this task cannot be gated")
                invalid.append(f"{t}: missing prediction file"); overall_rc = 1
                continue
            try:
                r = g.gate_task(t, tps, aps, cps, g.task_metric(t, a.metric), a.delta, no_anchor=bool(a.no_anchor))
            except ValueError as e:
                print(f"  {t:22s} {e}")
                invalid.append(f"{t}: {e}"); overall_rc = 1
                continue
            gated = r["band"] == "IN-BAND"
            tag = "" if gated else f"  (INFORMATIVE: {r['band']})"
            anccol = "      -" if a.no_anchor else f"{r['acc_anc']:7.3f}"
            print(f"  {r['task']:22s} {r['anchor']:7s} {r['n']:5d} {r['acc_treat']:6.3f} {anccol[1:]} {r['acc_ctl']:7.3f} "
                  f"{r['mean_d']:+10.3f} {r['lcb']:+7.3f} {r['ucb']:+7.3f} {r['gap']:6.3f} {r['band']:>9s}   "
                  f"{r['verdict']}{tag}")
            st = r["strict"]
            print(f"    all-correct rate: treatment {st['treat']:.3f}, anchor {st['anc']:.3f}, control {st['ctl']:.3f}"
                  + ("" if a.no_anchor else f". LCB against the control {r['lcb_ctl']:+.3f}"))
            if r["mc"] > 0.005:
                print(f"    note: the bounds vary by {r['mc']:.3f} across bootstrap seeds. Raise N_BOOT if that nears delta")
            if r["multi"]:
                sp = r["spread"]
                print(f"    runs: treatment R={r['runs']['treat']}, anchor R={r['runs']['anc']}, control "
                      f"R={r['runs']['ctl']}. Two-stage (item x run) bootstrap. Run-to-run SD of an item's score: "
                      f"treatment {sp['treat']:.3f}, anchor {sp['anc']:.3f}, control {sp['ctl']:.3f}")
            bad = []
            if r["multi"]:
                active = "ctl" if r["anchor"] == "control" else "anc"
                if r["runs"]["treat"] < 2 or r["runs"][active] < 2:
                    bad.append(f"non-deterministic engine: the treatment (R={r['runs']['treat']}) and the active "
                               f"anchor (R={r['runs'][active]}) both need R >= 2 runs for the two-stage estimand")
            if r["n"] < a.min_n:
                bad.append(f"n={r['n']} < {a.min_n}, too few paired items for a certification verdict")
            if r["lcb"] == r["ucb"] and a.engagement == "ignore":
                bad.append("zero-width interval with engagement unverified: identical arms could be the same decode")
            if not r["multi"]:
                for path_, what in ((tps[0], "treatment"), (cps[0] if a.no_anchor else aps[0], "active anchor")):
                    dok, dmsg = g.determinism_status(path_)
                    if not dok:
                        bad.append(f"{what}: {dmsg}"); break
            iok, imsgs, served = g.identity_status(tps, aps, cps, no_anchor=bool(a.no_anchor))
            if served:
                print("    served: " + ", ".join(f"{k}={v}" for k, v in served.items()))
            if not iok:
                bad.extend(imsgs)
            for tp_, ap_, cp_ in zip(tps, aps, cps):
                pkind, pmsg = g.provenance_status(tp_, ap_, cp_)
                if pkind != "OK":
                    bad.append(pmsg); break
                ok, msgs = g.arm_status(tp_, ap_, cp_, no_anchor=bool(a.no_anchor), expect_layers=a.expect_layers,
                                        arm_kv=kv_here, engagement=a.engagement)
                if not ok:
                    bad.extend(msgs); break
            r["served"] = served
            if r["inadmissible"]:
                bad.append(f"inadmissible: the anchor is {r['gap']:.3f} below the control, more than delta={a.delta:.2f}, "
                           f"so no bound against the anchor bounds the loss against the unquantized arm")
                cal_flag = True
            for b in bad:
                print(f"    {'warning' if a.screen else 'BLOCKING'}: {b}")
            r["blocking"] = bad
            rows.append(r)
            if bad and not a.screen:
                invalid.append(f"{t}: " + bad[0]); overall_rc = 1
                continue
            task_ns.append(r["n"])
            if gated:
                inband.append(r["verdict"])
                if required and g.matches_required(r["task"], required):
                    inband_required.append(r["task"])
        results[name] = rows
        if invalid:
            print(f"  => NO VERDICT: the intersection-union is INCOMPLETE ({len(invalid)} of {len(tasks)} requested "
                  f"task(s) could not be gated):")
            for msg in invalid:
                print(f"       - {msg}")
            print(f"     The bar is 'every in-band task'. A subset cannot support it.\n")
            overall_rc = 1
        elif not inband:
            print(f"  => INVALID: no task is in band (all saturated, floored or band-edge). Change the context length "
                  f"or the tasks.\n")
            overall_rc = 1
        elif all(v == "NON-INFERIOR" for v in inband) and required and not inband_required:
            print(f"  => NOT CERTIFIABLE: non-inferior on all {len(inband)} in-band task(s), but no in-band task "
                  f"matches the required pattern {required!r}.\n     That capability is untested, not passed.\n")
            overall_rc = 1
        elif all(v == "NON-INFERIOR" for v in inband):
            note = ""
            ns = sorted(set(task_ns))
            req = f" (incl. required {inband_required})" if required else ""
            if a.screen:
                print(f"  => SCREEN PASS (not a certification): non-inferior on all {len(inband)} in-band task(s)"
                      f"{req} at n={ns}.{note}\n     Re-run without --screen at n >= {a.min_n} for a verdict.\n")
            else:
                print(f"  => CERTIFIABLE: non-inferior on all {len(inband)} in-band task(s){req} at n={ns}.{note}\n")
        else:
            bad = [v for v in inband if v != "NON-INFERIOR"]
            print(f"  => FAILS: {bad.count('INFERIOR')} inferior, {bad.count('UNRESOLVED')} unresolved "
                  f"(every in-band task must pass).\n")
            overall_rc = 1
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"decodecert": __version__, "delta": a.delta, "screen": a.screen, "rc": overall_rc,
                       "treatments": results}, f, indent=1)
    return overall_rc


def compact(argv=None):
    ap = argparse.ArgumentParser(prog="decodecert compact", description=(
        "Replace each item's `input` with its SHA-256 and reduce path-like sidecar values to basenames, so a "
        "campaign's predictions can be shared as evidence. The judge gives the same verdict on the compacted "
        "files: scores depend only on `pred` and `outputs`, and pairing compares `input` values for equality."))
    ap.add_argument("src", help="an arm directory of <task>.jsonl (+ .meta.json sidecars)")
    ap.add_argument("dst", help="output directory (created)")
    a = ap.parse_args(argv)
    n = compact_dir(a.src, a.dst)
    print(f"compacted {n} file(s) into {a.dst}")
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help"):
        print("usage: decodecert {judge,compact} ...\n  judge    the verdict (decodecert judge -h)\n"
              "  compact  shareable evidence (decodecert compact -h)")
        return 0 if argv else 2
    cmd, rest = argv[0], argv[1:]
    if cmd == "judge":
        return judge(rest)
    if cmd == "compact":
        return compact(rest)
    print(f"decodecert: unknown command {cmd!r}", file=sys.stderr)
    return 2
