# Dataset-v1 recovery evidence and remaining limits

On November 20 the user supplied the producer's recovered account:

```bash
python -m telemetry_reasoning.sim.dataset --task all --pairs-per-task 500 --seed 723 --spread 0.015 --calibration outputs/calibration/batch_20261030_144101_38130aff/pick_up_object/recommended_configs.csv outputs/calibration/batch_20261030_144101_38130aff/transport_object/recommended_configs.csv
```

The producer reports eight original calibration files in those two task
directories and an endpoint audit at `runs/track2-observed-outcomes.json`. Neither
path currently exists in the Mac workspace. They must be shared before their
bytes, configuration contents and counts can be verified. The upstream commit
`3cb4e04` contains the audit program, not its output or the calibration files.

The producer identifies generator commit
`73eeb975c2593e7fe8ad7a8a31a6253693303784` and Menagerie revision
`f3b6013629c7b94f8ee93fd977b161fa8350f9bc`. Local Git confirms those source
references. The three supplied SHA-256 digests match local `pickup.xml`,
`panda.xml`, and `hand.xml`. Git blob IDs from `git ls-tree` are SHA-1 object
identities, not SHA-256 hashes of uncommitted producer files.

The producer's current Python 3.14.7 / MuJoCo 3.17.0 / NumPy 2.5.4 environment
does not establish the October 30 environment. The Mac validation environment
is separately measured as Python 3.13.3 / MuJoCo 3.3.7 / NumPy 2.5.4. Do not
replace either record with the other or label a current environment original.

Original diagnostics include durations and absolute activation times, but no
original task clock origins or exact terminal-step object states. The published
sidecars explicitly derive origins from nominal replay; they are recovery
evidence with that limitation. Final sampled object observations can establish
sampled geometric goals, not exact terminal state or settled transport velocity.

The existing representative replay mismatches archived trajectories in the
tested runtime. Full replay is not justified until representative agreement is
obtained in an evidenced candidate environment. Original v1 bytes and all old
receipts remain unchanged.

A new physically recorded dataset can provide a separately versioned study
source after an explicit dataset-scope decision. Regeneration cannot certify
original v1 or retroactively create its missing records. The new producer has
already passed a native pilot and complete 50-condition calibration; measured
generation estimates and a bounded demonstration will inform that decision.
