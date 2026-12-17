# R14: Final Held-Out Test Study (frozen R09 model)

> **R14 lab execution record.** The frozen study ran on December 16, 2026. The commands below record the lab setup. For the published outcomes and a CPU check using public artifacts, see the [held-out study report](../results/r14-held-out/REPORT.md) and [verification instructions](../README.md#reproduce-the-held-out-summary).

One-time evaluation of the frozen model on the **200 held-out test pairs**
(100 `pick_up_object`, 100 `transport_object`). Nothing from the test split has
been used for annotation, training, tuning or checkpoint selection. **Run it
once. Do not change prompts, decoding, configs or the adapter after seeing test
outputs.** Refusals, abstentions and errors stay in the denominators.

| Condition | What runs | Where |
| --- | --- | --- |
| B1 | rules, failure-only view | lab PC CPU |
| B2 / B3 | base Llama-3.1-8B-Instruct (NF4), failure-only / paired without divergence | lab PC GPU |
| Main | base model, paired view + divergence | lab PC GPU |
| **Main + R09** | main prompt with the frozen round-1 DPO adapter (weights SHA-256 `0641229b…b439`) | lab PC GPU |

All LLM conditions use `configs/llm-dpo-pilot-49k-v1.yaml` (the same profile as
the R10–R13 dev evaluations): 49,152-token context, greedy, seed 723,
`observed_json_v2`, NF4/BF16. Expected wall time: roughly 2–4 hours on the
RTX 5090 (longer if more test prompts fit than in dev).

## Step 1 — Prepare the job (on the Mac that has the data)

Commit the three new scripts first, so the packaged source is a clean commit:

```bash
cd /Users/arikgershman/Desktop/CMSC723/telemetry-failure-explainability
git add scripts/prepare_final_study.py scripts/run_final_study.sh scripts/summarize_final_study.py docs/ALIENWARE_RUNBOOK_12_FINAL_TEST.md
git commit -m "Add one-time held-out test study runner (R14)"
PYTHONPATH=src .venv/bin/python scripts/prepare_final_study.py \
  --bt-root data/processed/production-v2-20261120 \
  --manifest runs/dataset-v2-certification-20261120/handoff/dataset_manifest.json \
  --adapter-package runs/r09-adapter-recovery-20261125/package \
  --output-dir runs/final-test-20261211-r14
```

It refuses to continue if the adapter weights are not the recovered R09 bytes
or if tracked source has uncommitted edits. Untracked files are excluded. It
prints the test-pair counts (expect 100 and 100).

## Step 2 — Copy to the lab PC

```bash
scp runs/final-test-20261211-r14/final-test-20261211-r14.tar.gz \
    runs/final-test-20261211-r14/final-test-20261211-r14.tar.gz.sha256 \
    a7l6@10.229.45.109:/home/a7l6/CMSC723/
```

## Step 3 — Run on the lab PC (over SSH, inside tmux)

```bash
ssh -t a7l6@10.229.45.109 tmux new -s final
# Inside the Alienware tmux shell
cd "$HOME/CMSC723" && sha256sum -c final-test-20261211-r14.tar.gz.sha256 \
  && tar -xzf final-test-20261211-r14.tar.gz && cd final-test-20261211-r14 \
  && bash run_final_study.sh --reuse-training-env "$HOME/CMSC723/training-capacity-20261121-r06/.venv-training"
```

- Detach with `Ctrl-b d`; reattach later with `tmux attach -t final`.
- Watch progress from another SSH session: `tail -f ~/CMSC723/final-test-20261211-r14/results/progress.log`.
- If the SSH session, tmux or the machine dies, run the same `bash run_final_study.sh …` line again from
  the job directory. Completed stages are skipped. If interrupted mid-inference, the
  unfinished task/condition stage starts again from the beginning.
- Stage order is final model first (`adapter-*`), then `base-main-*`, then `base-b2b3-*`, so the most
  important numbers exist even if a later stage fails.

After all inference stages finish, the runner attempts scoring and writes
`~/CMSC723/final-test-results-20261211-r14.tar.gz` (+ `.sha256`).

## Step 4 — Bring results back

```bash
cd /Users/arikgershman/Desktop/CMSC723/telemetry-failure-explainability/runs/final-test-20261211-r14
scp 'a7l6@10.229.45.109:/home/a7l6/CMSC723/final-test-results-20261211-r14.tar.gz*' .
shasum -a 256 -c final-test-results-20261211-r14.tar.gz.sha256 && mkdir returned \
  && tar -xzf final-test-results-20261211-r14.tar.gz -C returned
cat returned/results/runner_exit.json
# Confirm script_exit_code is 0 before scoring.
```

The saved training environment lacks Matplotlib. Run the commands below on the
Mac if the returned archive has no `results/summary.md`. Use the packaged
scoring code and configuration.

```bash
cd /Users/arikgershman/Desktop/CMSC723/telemetry-failure-explainability
(
set -e
J=runs/final-test-20261211-r14/final-test-20261211-r14
R=runs/final-test-20261211-r14/returned/results
export PYTHONPATH="$J/source/src" MPLBACKEND=Agg
for T in pick_up_object transport_object; do
  .venv/bin/python "$J/source/scripts/evaluate.py" --metadata $J/inputs/test/$T/metadata.csv --bt-dir $J/inputs/test/$T/bt \
    --manifest $J/inputs/test/$T/eval_manifest.json --split test --config "$J/source/configs/eval-study-v1.yaml" \
    --predictions $R/rules/$T/baseline_1.jsonl $R/base-b2b3/$T/baseline_2.jsonl $R/base-b2b3/$T/baseline_3.jsonl $R/base-main/$T/main.jsonl \
    --run-manifest $R/rules/$T/baseline_1.manifest.json $R/base-b2b3/$T/run_manifest.json $R/base-main/$T/run_manifest.json \
    --output-dir $R/eval/base/$T
  .venv/bin/python "$J/source/scripts/evaluate.py" --metadata $J/inputs/test/$T/metadata.csv --bt-dir $J/inputs/test/$T/bt \
    --manifest $J/inputs/test/$T/eval_manifest.json --split test --config "$J/source/configs/eval-study-v1.yaml" --variants main \
    --predictions $R/adapter/$T/main.jsonl --run-manifest $R/adapter/$T/run_manifest.json \
    --output-dir $R/eval/adapter/$T
done
.venv/bin/python "$J/source/scripts/summarize_final_study.py" --job-root "$J" --results "$R"
)
cat runs/final-test-20261211-r14/returned/results/summary.md
```

## Outputs

- `results/summary.md` / `summary.csv` report full-set and fitting-only mode,
  subtask and joint accuracy, input-fit rate, answer coverage, evidence support,
  and per-task macro-F1. An LLM input fits when its tokens plus the reserved
  2,048 output tokens are at most 49,152. Fitting inputs remain in the fitting
  denominator even when they yield an abstention or error. The earlier CPU
  audit found that 99 of 200 main prompts fit. Fit metrics do not apply to B1.
  Pooled evidence support uses the total supported and verifiable citation counts.
- `results/eval/{base,adapter}/<task>/metrics.json`: full metrics, including grouped
  (initial-condition) bootstrap intervals; `rubric_blinded.csv` for human explanation review.
- `results/{adapter,base-main,base-b2b3}/<task>/completions.jsonl`: exact raw model outputs.
- `results/stages.tsv`, `progress.log`, per-stage logs, GPU snapshots.
