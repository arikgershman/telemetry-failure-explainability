# Baseline 1 observable audit, 2026-11-19

This is a code/observable audit and fresh smoke inspection, with no threshold
search or test-label tuning. `configs/rules.yaml` thresholds remain unchanged.
The archived eight-pair fresh smoke has seven abstentions, one diagnosis and
zero joint accuracy. It establishes neither calibration nor identifiable
initiating causes from failure-only telemetry.

| Observable | Producer definition | Rule interpretation and practical limit |
|---|---|---|
| Timestamp | Seconds from the first sample, logged at 50 Hz | Persistence uses retained timestamps; compressed samples do not establish continuous behavior between observations. |
| `gripper_state` | `1 - sum(finger openings)/0.08`, clipped to [0,1] | Closure hysteresis is observable. Finger closure alone does not prove a stable object grasp. |
| `gripper_force` | Sum of magnitudes of finger actuator generalized forces, N | The 8 N rule measures actuator effort, not direct grasp force or friction. Its default is not producer-calibrated. |
| `contact_force` | Sum of normal-force magnitudes for all cube contacts, N | Includes table contact and cannot isolate finger support. It is cited as an observation. |
| EE/object positions | Metres; EE reference is hand pose plus local [0,0,0.103] | Pickup offsets assume alignment geometry. The 0.05 m grasp offset needs validation against controller/object geometry. |
| EE/object quaternions | World-frame body orientation, w/x/y/z | Relative angle is observable, but aligned body axes need not be the commanded grasp orientation. Frames and object symmetry need validation. |
| Retained EE displacement/time | Metres/second between retained samples | Lower bound on interval-average path speed, not commanded speed, an injection multiplier or an instantaneous peak. Default limit is uncalibrated. |
| Object following EE | Observed object and EE displacement | A shared downstream symptom, insufficient by itself to identify a fault. |
| Transport target | Absent from failure-only consumer inputs | Destination position/orientation errors cannot be inferred by importing success traces, hidden targets or perturbation labels. |

Implementation sources are `sim/telemetry.py`, `models/rule_based.py`,
`configs/rules.yaml` and the strict failure-only view in `schemas.py`. The rule
entry point recursively rejects labels, success traces, divergence, perturbation
records, filenames and seeds. This audit preserves that boundary.

Low-effort persistence joins consecutive retained low-force samples across
eligible stages. It does not establish continuous low effort across an unobserved
interval. Speed requires at least two above-limit intervals within one stage,
actual elapsed duration and no reversing adjacent displacement vectors. Neither
rule reconstructs dropped raw samples. `trace_end` does not explain why recording
stopped or establish physical failure onset.

The fresh pickup smoke's only non-null prediction is `position_error` in
`approach` for `pick_up_object_006`, with observed EE/object XY separation about
0.027 m and a 0.020 m default limit. Storage metadata identifies an orientation
perturbation. The visible position symptom cannot distinguish an initiating
position fault from an orientation fault that changed the trajectory. The other
pickup rows abstain on competing position/orientation symptoms; transport rows
abstain. Matching eight labels by changing thresholds would not establish
missing geometric/force semantics or a causal discriminator.

Existing rule regressions cover all five mechanisms, healthy pickup/transport,
brief force dips, open-gripper low effort, release/low-effort dominance,
quaternion sign invariance, target unobservability, compressed uneven speed
samples, spikes, stage boundaries and competing symptoms. These are engineering
checks, not calibrated real-data quality evidence. A justified future change
requires producer-confirmed targets/frames/force semantics and a declared bounded
grouped train/dev calibration, frozen before test. Failure-onset scoring requires
an independently validated physical reference; injection time and a latest cited
timestamp remain separate quantities.
