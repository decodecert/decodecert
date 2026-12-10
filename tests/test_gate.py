"""Tests for the judge. No GPU, no model; synthetic prediction files.

    python tests/test_gate.py      # script form
    pytest tests                   # discoverable

The admissibility tests run the real command line end to end, because the defects they pin lived in the control
flow of the verdict, not in the per-task statistics.
"""
import json
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from decodecert import gate as g  # noqa: E402
from decodecert.compact import compact_dir  # noqa: E402

T = "niah_multikey_2"
VT = "vt_c2h4"          # a task matching the required pattern, so pass paths can be exercised
KV = ["--arm-kv", "treatment=sparse_kv", "--arm-kv", "anchor=fp8", "--arm-kv", "control=auto"]


def _corr(i, thr):
    return (i * 7 + 3) % 100 < thr          # exactly thr/100 correct (7 coprime to 100)


def _write(root, name, thr, meta=None, mirror=None, n=100, task=None, index=None):
    os.makedirs(os.path.join(root, name), exist_ok=True)
    p = os.path.join(root, name, f"{task or T}.jsonl")
    with open(p, "w") as f:
        for i in range(n):
            c = _corr(i, thr) if mirror is None else mirror[i]
            f.write(json.dumps({"index": (i if index is None else index(i)), "pred": (f"KEY{i}" if c else "no"),
                                "input": f"p{i}", "outputs": [f"KEY{i}"]}) + "\n")
    if meta is not None:
        with open(p + ".meta.json", "w") as f:
            json.dump(meta, f)
    return p


def _paths(root, treat, task=None):
    return tuple(os.path.join(root, d, f"{task or T}.jsonl") for d in (treat, "anchor", "control"))


def test_verdicts_and_band():
    with tempfile.TemporaryDirectory() as root:
        anc = [_corr(i, 80) for i in range(100)]
        _write(root, "anchor", 80, mirror=anc)
        _write(root, "control", 82)
        _write(root, "tNI", 0, mirror=anc)              # treatment == anchor: d = 0, NON-INFERIOR
        _write(root, "tINF", 50)                        # 0.50 vs 0.80: INFERIOR (UCB < -delta)
        rn = g.gate_task(T, *_paths(root, "tNI"))
        assert rn["band"] == "IN-BAND" and rn["verdict"] == "NON-INFERIOR" and rn["lcb"] > -0.05, rn
        ri = g.gate_task(T, *_paths(root, "tINF"))
        assert ri["verdict"] == "INFERIOR" and ri["ucb"] < -0.05, ri


def test_saturated_anchor_not_gated():
    with tempfile.TemporaryDirectory() as root:
        _write(root, "anchor", 97); _write(root, "control", 97); _write(root, "tSAT", 96)
        assert g.gate_task(T, *_paths(root, "tSAT"))["band"] == "SATURATED"


def test_floor_and_band_edge():
    with tempfile.TemporaryDirectory() as root:
        _write(root, "anchor", 30); _write(root, "control", 32); _write(root, "t", 29)
        assert g.gate_task(T, *_paths(root, "t"))["band"] == "FLOOR"
        _write(root, "anchor", 89); _write(root, "control", 90); _write(root, "t", 88)
        assert g.gate_task(T, *_paths(root, "t"))["band"] == "BAND-EDGE"     # interval straddles 0.90


def test_anchor_gap():
    with tempfile.TemporaryDirectory() as root:
        _write(root, "anchor", 80); _write(root, "control", 92); _write(root, "t", 79)
        assert abs(g.gate_task(T, *_paths(root, "t"))["gap"] - 0.12) < 1e-6


def test_anchor_over_delta_below_control_is_inadmissible():
    """Any anchor more than delta below the control makes the task inadmissible, whether 6 points or 77 below. The
    anchor is never silently replaced, so a worse anchor cannot unblock a campaign."""
    with tempfile.TemporaryDirectory() as root:
        _write(root, "anchor", 3); _write(root, "control", 80); _write(root, "t", 79)
        r = g.gate_task(T, *_paths(root, "t"))
        assert r["anchor"] == "anchor" and r["inadmissible"] and abs(r["acc_anc"] - 0.03) < 1e-9, r
        _write(root, "anchor", 74)
        assert g.gate_task(T, *_paths(root, "t"))["inadmissible"]            # 6 points below
        _write(root, "anchor", 77)
        assert not g.gate_task(T, *_paths(root, "t"))["inadmissible"]        # 3 points below


def test_provenance_check():
    with tempfile.TemporaryDirectory() as root:
        m = {"model": "MODEL_X", "max_model_len": 1000, "tp": 1, "device": "GPU_A"}
        _write(root, "anchor", 80, meta=m); _write(root, "control", 82, meta=m)
        _write(root, "tOK", 79, meta={**m, "util": 0.8, "kv_served": "sparse_kv"})   # util/kv may differ
        _write(root, "tTP", 79, meta={**m, "tp": 2})
        _write(root, "tDEV", 79, meta={**m, "device": "GPU_B"})
        assert g.provenance_status(*_paths(root, "tOK"))[0] == "OK"
        assert g.provenance_status(*_paths(root, "tTP"))[0] == "MISMATCH"
        assert "device" in g.provenance_status(*_paths(root, "tDEV"))[1]
        _write(root, "tNOMETA", 79)
        assert g.provenance_status(*_paths(root, "tNOMETA"))[0] == "UNVERIFIED"


def test_required_pattern():
    for v in ("vt", "vt_c2h4", "vt_c3h4", "vt_c4h4", "vt_h6"):
        assert g.matches_required(v)
    for v in ("cwe", "fwe"):
        assert g.matches_required(v)
    for n in ("niah_multikey_2", "niah_multivalue", "qa_1", "qa_2", "pivot"):
        assert not g.matches_required(n)
    assert g.matches_required("hop3", r"^hop")


def test_no_anchor_is_control_and_labeled():
    with tempfile.TemporaryDirectory() as root:
        ctl = [_corr(i, 80) for i in range(100)]
        _write(root, "control", 80, mirror=ctl)
        _write(root, "anchor", 3)                        # a dead anchor dir that must not be read under no_anchor
        _write(root, "t", 0, mirror=ctl)
        tp, ap, cp = _paths(root, "t")
        r = g.gate_task(T, tp, ap, cp, no_anchor=True)
        assert r["anchor"] == "control" and r["verdict"] == "NON-INFERIOR" and r["gap"] == 0.0, r
        assert abs(r["acc_anc"] - r["acc_ctl"]) < 1e-9
        r2 = g.gate_task(T, tp, ap, cp, no_anchor=False)
        assert r2["acc_anc"] < 0.1 and r2["anchor"] == "anchor" and r2["inadmissible"]
        assert r["acc_anc"] != r2["acc_anc"], "--no-anchor must not read the anchor dir at all"


_DET = {"items": 60, "identical": 60, "byte_identical": True}
_T_META = {"model": "m", "max_model_len": 65536, "tp": 1, "device": "GPU_A",
           "engaged_count": 32, "ran_dense_count": 0, "kv_served": "sparse_kv", "determinism": _DET}
_A_META = {**_T_META, "engaged_count": 0, "kv_served": "fp8"}
_C_META = {**_T_META, "engaged_count": 0, "kv_served": "auto"}


def _cli(root, treat="t", tasks=None, extra=(), anchor="anchor", control="control"):
    cmd = [sys.executable, "-m", "decodecert", "judge", "--anchor", anchor if "/" in anchor else os.path.join(root, anchor),
           "--control", control if "/" in control else os.path.join(root, control),
           "--treatment", f"{treat}={treat if '/' in treat else os.path.join(root, treat)}",
           "--tasks", tasks or VT, *KV, *extra]
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=os.path.join(os.path.dirname(__file__), ".."))
    return p.returncode, p.stdout + p.stderr


def _fixture(root, n=100, t_meta=None, a_meta=None, tp=None, identical=False):
    """A clean passing campaign: anchor in band, treatment slightly under it."""
    anc = [_corr(i, 80) for i in range(n)]
    tr = anc if identical else [c and (i % 50 != 0) for i, c in enumerate(anc)]
    m = (lambda b: b) if tp is None else (lambda b: {**b, "tp": tp})
    _write(root, "anchor", 80, mirror=anc, meta=m(a_meta or _A_META), n=n, task=VT)
    _write(root, "control", 82, meta=m(_C_META), n=n, task=VT)
    _write(root, "t", 0, mirror=tr, meta=m(t_meta or _T_META), n=n, task=VT)


def test_min_n_blocks_a_tiny_verdict():
    with tempfile.TemporaryDirectory() as root:
        _fixture(root, identical=True)                   # n = 100 < 500
        rc, out = _cli(root)
        assert "CERTIFIABLE" not in out and "NO VERDICT" in out and rc != 0, out
        assert "< 500" in out and " 100 " in out, out
        rc2, out2 = _cli(root, extra=("--screen",))
        assert "SCREEN PASS" in out2 and "CERTIFIABLE" not in out2 and rc2 == 0, out2


def test_missing_task_file_yields_no_verdict():
    with tempfile.TemporaryDirectory() as root:
        _fixture(root, n=600)
        rc, out = _cli(root, tasks=f"{VT},niah_multikey_3")
        assert "CERTIFIABLE" not in out and "INCOMPLETE" in out and rc != 0, out


def test_provenance_mismatch_blocks():
    with tempfile.TemporaryDirectory() as root:
        _fixture(root, n=600, t_meta={**_T_META, "tp": 4, "device": "GPU_B"})
        rc, out = _cli(root)
        assert "CERTIFIABLE" not in out and rc != 0 and "MISMATCH" in out, out
        assert "tp=" in out and "device=" in out, "every differing key must be reported:\n" + out


def test_control_dir_passed_as_anchor_is_caught():
    with tempfile.TemporaryDirectory() as root:
        _fixture(root, n=600, a_meta=_C_META)           # an 'anchor' whose sidecar says it served the control dtype
        rc, out = _cli(root)
        assert "CERTIFIABLE" not in out and rc != 0 and "NOT what it is labeled" in out, out


def test_silent_dense_treatment_is_caught():
    with tempfile.TemporaryDirectory() as root:
        _fixture(root, n=600, t_meta={**_T_META, "engaged_count": 0})
        rc, out = _cli(root)
        assert "CERTIFIABLE" not in out and rc != 0 and "never engaged" in out, out
        _fixture(root, n=600, t_meta={k: v for k, v in _T_META.items() if k != "engaged_count"})
        rc, out = _cli(root)
        assert rc != 0 and "no engaged_count" in out, out
        rc, out = _cli(root, extra=("--engagement", "ignore"))
        assert rc == 0 and "CERTIFIABLE" in out, out


def test_expect_layers_asserts_per_rank_coverage():
    with tempfile.TemporaryDirectory() as root:
        _fixture(root, n=600, tp=4, t_meta={**_T_META, "tp": 4, "engaged_count": 320})
        rc, out = _cli(root, extra=("--expect-layers", "80"))
        assert "CERTIFIABLE" in out and rc == 0, out
        rc2, out2 = _cli(root, extra=("--expect-layers", "88"))
        assert "CERTIFIABLE" not in out2 and rc2 != 0 and "did not own every layer" in out2, out2


def test_admissibility_failure_blocks():
    with tempfile.TemporaryDirectory() as root:
        anc = [_corr(i, 78) for i in range(600)]
        tr = [c and (i % 50 != 0) for i, c in enumerate(anc)]
        _write(root, "anchor", 78, mirror=anc, meta=_A_META, n=600, task=VT)
        _write(root, "control", 88, meta=_C_META, n=600, task=VT)     # gap 0.10 > delta
        _write(root, "t", 0, mirror=tr, meta=_T_META, n=600, task=VT)
        rc, out = _cli(root)
        assert "CERTIFIABLE" not in out and rc != 0 and "inadmissible" in out, out


def test_required_task_guard():
    with tempfile.TemporaryDirectory() as root:
        anc = [_corr(i, 80) for i in range(600)]
        tr = [c and (i % 50 != 0) for i, c in enumerate(anc)]
        _write(root, "anchor", 80, mirror=anc, meta=_A_META, n=600, task=T)
        _write(root, "control", 82, meta=_C_META, n=600, task=T)
        _write(root, "t", 0, mirror=tr, meta=_T_META, n=600, task=T)
        rc, out = _cli(root, tasks=T)                     # non-inferior, but no in-band required task
        assert rc != 0 and "NOT CERTIFIABLE" in out and "untested" in out, out
        rc, out = _cli(root, tasks=T, extra=("--required", ""))
        assert rc == 0 and "CERTIFIABLE" in out, out


def test_treatment_name_defaults_to_directory():
    """--treatment DIR without NAME= labels the block with the directory's last component."""
    with tempfile.TemporaryDirectory() as root:
        _fixture(root, n=600)
        cmd = [sys.executable, "-m", "decodecert", "judge", "--anchor", os.path.join(root, "anchor"),
               "--control", os.path.join(root, "control"), "--treatment", os.path.join(root, "t") + "/",
               "--tasks", VT, *KV]
        p = subprocess.run(cmd, capture_output=True, text=True, cwd=os.path.join(os.path.dirname(__file__), ".."))
        out = p.stdout + p.stderr
        assert p.returncode == 0 and "== treatment: t ==" in out and "CERTIFIABLE" in out, out


def test_identity_checks_need_no_pins():
    """Without --arm-kv the judge still refuses a control passed as the anchor, a treatment that served the same thing
    as a full-attention arm, and a run list that mixes configurations, and it prints what each arm served."""
    with tempfile.TemporaryDirectory() as root:
        _fixture(root, n=600)
        base = [sys.executable, "-m", "decodecert", "judge", "--control", os.path.join(root, "control"),
                "--treatment", f"t={os.path.join(root, 't')}", "--tasks", VT]
        run = lambda extra: subprocess.run(base + extra, capture_output=True, text=True,  # noqa: E731
                                           cwd=os.path.join(os.path.dirname(__file__), ".."))
        p = run(["--anchor", os.path.join(root, "anchor")])
        out = p.stdout + p.stderr
        assert p.returncode == 0 and "served: treatment=sparse_kv, control=auto, anchor=fp8" in out, out
        p = run(["--anchor", os.path.join(root, "control")])                 # control passed as the anchor
        out = p.stdout + p.stderr
        assert p.returncode != 0 and "anchor and control both served" in out and "CERTIFIABLE" not in out, out
        _write(root, "tdense", 0, mirror=[_corr(i, 80) and (i % 50 != 0) for i in range(600)],
               meta={**_T_META, "kv_served": "auto"}, n=600, task=VT)       # a full-attention run as the treatment
        p = subprocess.run(base[:4] + ["--control", os.path.join(root, "control"), "--anchor", os.path.join(root, "anchor"),
                           "--treatment", f"d={os.path.join(root, 'tdense')}", "--tasks", VT],
                           capture_output=True, text=True, cwd=os.path.join(os.path.dirname(__file__), ".."))
        out = p.stdout + p.stderr
        assert p.returncode != 0 and "treatment and control both served" in out, out
        _write(root, "t_r2", 0, mirror=[_corr(i, 80) and (i % 50 != 0) for i in range(600)],
               meta={**_T_META, "kv_served": "other_kv"}, n=600, task=VT)   # a run from another configuration
        p = run(["--anchor", os.path.join(root, "anchor") + "," + os.path.join(root, "anchor"),
                 "--control", os.path.join(root, "control") + "," + os.path.join(root, "control"),
                 "--treatment", f"t={os.path.join(root, 't')},{os.path.join(root, 't_r2')}"])
        out = p.stdout + p.stderr
        assert p.returncode != 0 and "its runs served different things" in out, out


def test_version_in_banner_and_json():
    import decodecert
    with tempfile.TemporaryDirectory() as root:
        _fixture(root, n=600)
        rc, out = _cli(root, extra=("--json", os.path.join(root, "v.json")))
        assert rc == 0 and f"decodecert {decodecert.__version__}:" in out, out
        assert json.load(open(os.path.join(root, "v.json")))["decodecert"] == decodecert.__version__


def test_outputs_must_agree_across_arms():
    with tempfile.TemporaryDirectory() as root:
        _write(root, "anchor", 80); _write(root, "control", 82); _write(root, "t", 79)
        p = os.path.join(root, "t", f"{T}.jsonl")
        rows = [json.loads(l) for l in open(p)]
        rows[3]["outputs"] = ["EDITED"]
        with open(p, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        try:
            g.gate_task(T, *_paths(root, "t")); raise AssertionError("expected INVALID")
        except ValueError as e:
            assert "correct answers differ" in str(e)


def test_metric_auto_is_part_for_qa():
    assert g.task_metric("qa_2") == "part" and g.task_metric("vt_c2h4") == "all"
    assert g.task_metric("qa_2", "all") == "all"


def test_single_run_needs_determinism_record():
    """A single-run certification is blocked unless the treatment's and the active anchor's sidecars record a
    determinism check of at least 60 byte-identical items."""
    with tempfile.TemporaryDirectory() as root:
        _fixture(root, n=600, t_meta={k: v for k, v in _T_META.items() if k != "determinism"})
        rc, out = _cli(root)
        assert rc != 0 and "determinism record" in out and "CERTIFIABLE" not in out, out
        _fixture(root, n=600, t_meta={**_T_META, "determinism": {"items": 12, "identical": 12, "byte_identical": True}})
        rc, out = _cli(root)
        assert rc != 0 and "need at least 60" in out, out
        _fixture(root, n=600)
        rc, out = _cli(root)
        assert rc == 0 and "all-correct rate" in out and "LCB against the control" in out, out


def test_identical_arms_certify_when_engagement_is_verified():
    """d = 0 on every item with a verified engaged treatment is the strongest non-inferiority evidence and certifies.
    With engagement unverified the zero-width interval blocks instead."""
    with tempfile.TemporaryDirectory() as root:
        _fixture(root, n=600, identical=True)
        rc, out = _cli(root)
        assert rc == 0 and "CERTIFIABLE" in out, out
        rc, out = _cli(root, extra=("--engagement", "ignore"))
        assert rc != 0 and "zero-width" in out, out


def test_named_treatment_arm_kv():
    """--arm-kv treatment@NAME=VALUE binds one named treatment; a wrong value for that name blocks it alone."""
    with tempfile.TemporaryDirectory() as root:
        _fixture(root, n=600)
        _write(root, "t2", 0, mirror=[_corr(i, 80) and (i % 40 != 0) for i in range(600)],
               meta={**_T_META, "kv_served": "other_kv"}, n=600, task=VT)
        cmd = [sys.executable, "-m", "decodecert", "judge", "--anchor", os.path.join(root, "anchor"),
               "--control", os.path.join(root, "control"), "--treatment", f"t={os.path.join(root, 't')}",
               "--treatment", f"t2={os.path.join(root, 't2')}", "--tasks", VT, "--arm-kv", "anchor=fp8",
               "--arm-kv", "control=auto", "--arm-kv", "treatment@t=sparse_kv", "--arm-kv", "treatment@t2=other_kv"]
        p = subprocess.run(cmd, capture_output=True, text=True, cwd=os.path.join(os.path.dirname(__file__), ".."))
        out = p.stdout + p.stderr
        assert p.returncode == 0 and out.count("CERTIFIABLE") == 2, out
        cmd[-1] = "treatment@t2=sparse_kv"                       # wrong for t2 only
        p = subprocess.run(cmd, capture_output=True, text=True, cwd=os.path.join(os.path.dirname(__file__), ".."))
        out = p.stdout + p.stderr
        assert p.returncode != 0 and "NOT what it is labeled" in out and out.count("=> CERTIFIABLE") == 1, out


def test_a_clean_campaign_certifies():
    with tempfile.TemporaryDirectory() as root:
        _fixture(root, n=600)
        rc, out = _cli(root, extra=("--json", os.path.join(root, "out.json")))
        assert "CERTIFIABLE" in out and rc == 0 and " 600 " in out, out
        j = json.load(open(os.path.join(root, "out.json")))
        assert j["rc"] == 0 and j["treatments"]["t"][0]["verdict"] == "NON-INFERIOR"


def test_duplicate_index_pairs_every_item():
    with tempfile.TemporaryDirectory() as root:
        dup = lambda i: i % 63                                   # noqa: E731
        _write(root, "anchor", 80, index=dup); _write(root, "control", 82, index=dup); _write(root, "t", 79, index=dup)
        r = g.gate_task(T, *_paths(root, "t"))
        assert r["n"] == 100 and abs(r["acc_anc"] - 0.80) < 1e-9 and abs(r["acc_treat"] - 0.79) < 1e-9
        _write(root, "short", 79, index=dup, n=90)
        try:
            g.gate_task(T, *_paths(root, "short")); raise AssertionError("expected INVALID")
        except ValueError as e:
            assert "duplicated" in str(e)
        _write(root, "anchor", 80); _write(root, "control", 82); _write(root, "short_u", 79, n=90)
        assert g.gate_task(T, *_paths(root, "short_u"))["n"] == 90


def test_two_stage_runs():
    import random
    with tempfile.TemporaryDirectory() as root:
        anc = [_corr(i, 80) for i in range(100)]
        tr = [c and (i % 50 != 0) for i, c in enumerate(anc)]
        for r in (1, 2, 3):
            _write(root, f"anchor_r{r}", 80, mirror=anc); _write(root, f"control_r{r}", 82); _write(root, f"t_r{r}", 0, mirror=tr)
        P = lambda name, R: [os.path.join(root, f"{name}_r{r}", f"{T}.jsonl") for r in range(1, R + 1)]  # noqa: E731
        one = g.gate_task(T, P("t", 1)[0], P("anchor", 1)[0], P("control", 1)[0])
        same = g.gate_task(T, P("t", 3), P("anchor", 3), P("control", 3))
        assert same["multi"] and same["runs"] == dict(treat=3, anc=3, ctl=3)
        assert abs(same["mean_d"] - one["mean_d"]) < 1e-9 and abs(same["lcb"] - one["lcb"]) < 0.01
        assert same["spread"]["treat"] == 0.0
        rng = random.Random(7)
        for r in (1, 2, 3):
            _write(root, f"tn_r{r}", 0, mirror=[(not c) if rng.random() < 0.15 else c for c in tr])
        noisy = g.gate_task(T, P("tn", 3), P("anchor", 3), P("control", 3))
        assert noisy["spread"]["treat"] > 0.1
        assert (noisy["ucb"] - noisy["lcb"]) > (same["ucb"] - same["lcb"])


def test_two_stage_cli_and_cert_rule():
    with tempfile.TemporaryDirectory() as root:
        _fixture(root, n=510)
        for r in (2, 3):
            _write(root, f"anchor_r{r}", 80, mirror=[_corr(i, 80) for i in range(510)], meta=_A_META, n=510, task=VT)
            _write(root, f"control_r{r}", 82, meta=_C_META, n=510, task=VT)
            _write(root, f"t_r{r}", 0, mirror=[(_corr(i, 80) and (i % 50 != 0)) for i in range(510)], meta=_T_META, n=510, task=VT)
        d = lambda name, R: ",".join([os.path.join(root, name)] + [os.path.join(root, f"{name}_r{r}") for r in range(2, R + 1)])  # noqa: E731
        rc, out = _cli(root, treat=d("t", 3), anchor=d("anchor", 3), control=d("control", 3))
        assert rc == 0 and "CERTIFIABLE" in out and "treatment R=3" in out, out[-900:]
        rc, out = _cli(root, treat=d("t", 3), anchor=d("anchor", 1), control=d("control", 1))
        assert rc != 0 and "R >= 2" in out and "CERTIFIABLE" not in out, out[-900:]


def test_compact_judges_identically():
    with tempfile.TemporaryDirectory() as root:
        _fixture(root, n=600, t_meta={**_T_META, "path": "/home/someone/private/proj.pt"})
        before = g.gate_task(VT, *_paths(root, "t", VT))
        for arm in ("t", "anchor", "control"):
            compact_dir(os.path.join(root, arm), os.path.join(root, "c", arm))
        after = g.gate_task(VT, *[os.path.join(root, "c", d, f"{VT}.jsonl") for d in ("t", "anchor", "control")])
        for k in ("n", "acc_treat", "acc_anc", "lcb", "ucb", "verdict", "band"):
            assert before[k] == after[k], (k, before[k], after[k])
        row = json.loads(open(os.path.join(root, "c", "t", f"{VT}.jsonl")).readline())
        assert row["input"].startswith("sha256:") and row["input_chars"] == 2
        meta = json.load(open(os.path.join(root, "c", "t", f"{VT}.jsonl.meta.json")))
        assert meta["path"] == "proj.pt"
        # a compacted treatment still pairs with compacted arms only; mixing raw and compacted is refused
        try:
            g.gate_task(VT, os.path.join(root, "c", "t", f"{VT}.jsonl"), *_paths(root, "t", VT)[1:])
            raise AssertionError("expected INVALID")
        except ValueError as e:
            assert "input mismatch" in str(e)


if __name__ == "__main__":
    fails = []
    for name, fn in sorted((k, v) for k, v in globals().items() if k.startswith("test_") and callable(v)):
        try:
            fn(); print(f"[decodecert] {name}: PASS")
        except AssertionError as e:
            print(f"[decodecert] {name}: FAIL: {e}"); fails.append(name)
    print(f"[decodecert] {'PASS' if not fails else 'FAIL ' + str(fails)}")
    sys.exit(0 if not fails else 2)
