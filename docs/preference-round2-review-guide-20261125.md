# Round-2 DPO expansion: on-policy correction review (24 new train + 4 new dev)

> **Historical project record.** This page describes the setup or status at that milestone. For the completed R14 evaluation and public verification steps, see the [submission README](../README.md).

This is the second correction-review round, following the verified R09/R10 pilot
(`runs/dpo-eval-20261125-r10/`). Your 8 Round-1 reviewed train pairs and 4 Round-1
reviewed dev pairs remain valid and will be combined with these new decisions
(target total: **32 unique train preference pairs + 8 unique dev preference pairs**).

Every item in this workbook starts from an actual **on-policy R09 NF4 adapter**
rollout (`C1`) on a brand-new, unique telemetry prompt (disjoint from R09 and
strictly within the 49,152-token budget; no test items are included). No
preference has been filled in for you.

## What to check closely (lessons from R09/R10)

1. **Mode confusion on grip failures (`position_error` bias):** In R10, the model
   frequently predicted `position_error` on `early_gripper_release` and
   `inadequate_grip_strength` even when its own prose and citations described
   dropping `contact_force` / `gripper_state`. Verify whether the initiating
   deviation is actually pose (`ee_pos`/`ee_quat`) vs grip (`gripper_state`,
   `gripper_force`, `contact_force` dropping while `ee_pos` stays close to the
   successful reference).
2. **Post-divergence timestamps over `t=0.0`:** Prefer citing exact observed
   failure samples at or after `first_divergence_timestamp` where the failure
   signature actually appears, rather than pre-divergence `t=0.0` / `t=0.02`
   samples that still match nominal behavior.
3. **Strict narrative restraint:** Fewer unsupported claims is BETTER. Check
   every claim in `explanation` against the visible telemetry and deterministic
   divergence. Reject unsupported additions (for example, claiming "low contact
   force" during `approach` when `contact_force` is unchanged, or citing joint
   velocities/torques when their deltas are negligible).
4. **Reference labels are reviewer context only:** Dataset reference mode/stage
   are shown to help verify telemetry; matching a label alone does not make an
   explanation supported. Never paste reference metadata into the model input.

## How to submit each item

1. Enter a stable reviewer ID at the top of the workbook. Inspect `C1` (the
   actual R09 NF4 model response) and its evidence against the visible telemetry.
2. If you can improve it, copy `C1` into the preferred-response JSON editor,
   edit it so mode, stage, citations, and explanation are fully grounded, select
   the correction as **preferred** and `C1` as **less preferred**, and click
   **Apply**. A correction may keep a correct diagnosis while fixing inaccurate
   prose or pre-divergence citations.
3. Keep the five response fields. For `status: "ok"`, use canonical mode/stage
   names, 1–2 exact observed failure citations, and an explanation within 512
   JSON-string bytes. For `status: "abstain"`, set both predictions to `null`
   and `evidence` to `[]`.
4. Write a short rationale stating why the preferred response is better. If `C1`
   is already completely accurate and well-grounded with no justified strict
   improvement, choose **"No change needed / no strict preference"** (do not
   manufacture a worse response just to create a pair).
5. Download the decisions JSONL (use partial downloads periodically to avoid
   relying solely on browser local storage) and save the final file in this
   packet's `completed-reviews/` folder.

Twenty-four items belong to the original `train` split and four belong to the
original `dev` split; the workbook does not reveal split assignments, and dev
items never enter optimization. All human edits will undergo a fresh exact
token/prefix/EOS audit against the 49,152-token ceiling before Round-2 CUDA
qualification and fresh-from-base DPO training.
