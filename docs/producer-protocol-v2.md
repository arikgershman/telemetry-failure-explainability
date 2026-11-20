# Proposed producer protocol v2

The current calibration command uses `configs/failure-candidates-v1.json`. This
is a **new proposed catalogue**, not recovered original calibration. Git history
and the available Nov. 18 source archive contain the broken `configs_for` import,
and no original candidate function or calibration CSVs were recovered. Archived
accepted diagnostics informed some proposed magnitudes; they do not establish
original candidate coverage or reliability. Original dataset bytes and receipts
remain unchanged.

Every new candidate has an explicit mechanism unit and a positive 100 ms delay.
The catalogue supports all five mechanisms on both tasks. The release continues
to use four modes; excessive speed is diagnostic and cannot become a released
mode through calibration alone.

Run the bounded pilot before production calibration:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
VECLIB_MAXIMUM_THREADS=1 PYTHONPATH=src .venv/bin/python \
  -m telemetry_reasoning.sim.calibrate_failures \
  --task all --conditions 1 --pilot --threshold 0.9 \
  --output runs/new-calibration-pilot
```

A production calibration uses all 50 conditions, omits `--pilot`, and preserves
the predeclared threshold. A candidate's physical failure rate, controller failure
rate, activation rate, accepted-pair rate, and controller/physical disagreements
are distinct fields. Qualification requires 50 independently successful nominal
conditions and an accepted-pair rate at least 0.9. Every accepted pair requires
controller failure plus independently recomputed terminal physical failure,
activated injection, valid telemetry, matching initial state, and matching,
nonempty pre-activation observations over every stored field at absolute
1e-8 tolerance and zero relative tolerance.

Calibration recommendations from a pilot, legacy controller-only calibration,
or an incomplete/corrupted calibration cannot be used by the new dataset CLI.
The full producer inputs and calibration artifact inventory bind exact source,
model and scene hashes; Python, MuJoCo and NumPy versions; configuration and
calibration input hashes; invocation; seed; spread; schedule; acceptance policy;
terminal measurements; and every rejected attempt. Per-episode provenance
includes the v2 run context. Standalone simulator runs and calibration runs with
no prior calibration input remain pending under certification requirements that
require a nonempty calibration inventory.

Commands publish only into absent destinations by renaming complete staging
folders. Failed/incomplete work stays in an explicitly named `.failed-*` sibling
with `run_status.json`; it is never a completed release. Existing outputs are
never overwritten, appended or resumed. There is currently no checkpoint/resume
interface: source or input changes require a new run. Long runs must use their
own complete, hashed, unchanged source snapshot.
