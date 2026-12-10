# Contributing

Issues and pull requests are welcome at https://github.com/decodecert/decodecert.

**Tests.** `python tests/test_gate.py` (or `pytest tests`) runs without a GPU. Every rule in `docs/PROTOCOL.md` has a
test that breaks it. A change to the verdict logic should add or change a test.

**Constants and rules.** The margin, the band, the item floor, and the bootstrap size in `decodecert/gate.py` are the
values of the tool's first certification program. A pull request may add options. It must not change a default or a
rule without saying so and why, and such a change is released as a new version, because the package version is the
protocol version that every verdict names.

**The example campaign.** Its verdicts must not change unless the pull request says so and why. The CI workflow
re-judges it on every push, including the treatment recorded as INFERIOR.

**Adding an example.** An example is a complete campaign: every arm's prediction files compacted with
`decodecert compact`, the sidecar records, the judge's output, and a `PLAN.md` written before the treatment ran that
states the engine, the model, the task, the length, the item count, and the number of runs. The verdict is published
whatever it is.

**Sign-off.** Commits carry a Developer Certificate of Origin sign-off (`git commit -s`).
