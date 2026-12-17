# R06 review preparation and bounded training capacity

> **Historical project record.** This page describes the setup or status at that milestone. For the completed R14 evaluation and public verification steps, see the [submission README](../README.md).

**November 22 update:** R06 returned a verified setup failure; no capacity length completed. Use [the R07 retry and revised review approach](r06-findings-and-review-approach-20261122.md). Bulk preference review is on hold, and eight actual-output diagnostic review cases are ready with the requested dataset reference labels. The preparation record below is historical.

R06 is ready for **actual reviewer timing and a user-executed Alienware capacity pilot**. It has not run on the GPU, and no genuine preferences or project-training qualification are claimed. R05 results, dataset-v2, original grouped splits and the sealed test cohort remain unchanged.

## Ready artifacts

- [Alienware upload, bounded execution, return and verification runbook](ALIENWARE_RUNBOOK_04_TRAINING_CAPACITY.md).
- [Coordinator review guide](review-preparation-r06-20261121.md). Four standalone reviewer ZIPs are under `runs/training-capacity-20261121-r06/reviewer-packets/`; each contains only its own HTML and neutral instructions. Begin with shared items P0023, P0027, P0035 and P0070, measure actual seconds, and use the partial-download button before deciding whether to complete the full allocation.
- Exact source revision: `015a789357d05510913d33860a2301a7e9aca46c`. GPU transfer: `runs/training-capacity-20261121-r06/transfer/training-capacity-20261121-r06.tar.gz`; SHA-256 `3a3953a5e90efad74361a3392fac740d4eedd5428696d4bced1f89c1e2232a92`, 2,727,295 bytes. Fresh extraction verifies 276 payload hashes and all 272 exact Git-archive source files, with no extra bytecode in the source tree.

## Review and complete-sequence evidence

All **99** R05 main responses independently bind to raw completions, predictions, BTs and exact prompts. Each has a proposed conservative alternative, never an assumed negative. The packet preserves **80 train / 19 dev**, ten original groups, and the existing 9/10 transport dev group. There are 57 diagnosis-versus-uncertainty and 42 abstention explanation comparisons. Randomized source IDs do not remove potential writing-style cues.

The real-data audit caught a protocol mismatch before any packet was distributed: proposed abstentions originally used structured citations, whereas the existing `observed_json_v2` protocol permits empty abstention evidence only. Policy v2 now copies exact observations literally into the explanation and retains grounding rows privately. It leaves the decoder unchanged. The rejected preparation and its source archive are retained at `runs/training-capacity-preparation-dcede28-20261121/PREPARATION_REJECTED.json`; they must not be used for review or GPU execution.

The final packet is `9933b18d4b90d188386d27e557f309741c84598e39e0b11d24781a998a69e33c`. All **198 complete candidate sequences** pass the locked tokenizer's prefix, EOS, loss-mask and context checks, without choosing an ordering. Train complete lengths range from 23,822 to 51,231 tokens; dev from 24,262 to 51,988. Completion tails range from 34 to 247 tokens including EOS. The longest prompt plus the declared reserve is 53,882 tokens. These are prospective candidate audits; genuine reviewer edits require fresh audits.

Four reviewers have 28, 28, 28 and 27 assignments if the entire packet is completed: 111 ratings including four shared items. Most items require one reviewer, so agreement evidence concerns only the shared items. Actual timing, decisions, ties, skips and disputes are still absent. Blank decision templates are independently rejected without producing training data.

## Capacity contract and verification

The pilot tries total lengths **24,576 / 32,768 / 49,152 / 57,344**, with a synthetic 512-token completion, at most four updates and no retry/shrinking after the first failure. It measures frozen-reference forward, policy forward/backward, gradients, an optimizer update, reference/base invariance, adapter/optimizer save and reload, and before/after reload inference. It persists stages before executing them and hashes completed-shape artifacts. The limit is 45 minutes between operations, with an external 60-minute timeout plus 30-second termination grace. Incomplete timeout receipts cannot establish verified capacity without their saved artifact inventory.

Training dependencies are installed in a new isolated Python 3.12 environment. The requirements now include the previously missing Pydantic pin. Exact package releases and declared CUDA support were checked against [the official Torch wheel index](https://download.pytorch.org/whl/cu130/torch/), [bitsandbytes documentation](https://huggingface.co/docs/bitsandbytes/installation) and package metadata. Package availability does not establish working NF4 kernels, long backward passes or sufficient GPU memory.

The returned-artifact verifier binds configuration, source modules and the shape plan, checks finite update/reference measurements, complete operation journals, saved sequence/reference/optimizer/adapter hashes and partial coverage. Every outcome remains `qualified_for_project_training=false`. A successful pilot does not qualify all 65,536-token inputs or substitute for genuine reviewed-data qualification.

Final executable verification: **1,730 passed, 3 skipped** in the full native suite (176.37 seconds). The three separate pinned training tests pass in their isolated tiny CPU environment, including actual optimizer and save/reload operations and corrupt-checkpoint rejection. Four actual rendered HTML scripts pass Node syntax checks; the new partial-export test executes JavaScript and verifies that blank/untouched items cannot become invented decisions. CPU tiny models are random and unquantized, with no NF4/CUDA acceptance.

Evidence is under `runs/training-capacity-20261121-r06/`: `source.json`, `candidate-preparation/`, `preference-packet/`, `review-handoff.json`, `capacity-audit/`, `transfer-verification.json`, `blank-review-guard.json`, `full-native-tests.log` and `pinned-tiny-training-tests.log`.

## Next dependencies

Return the capacity diagnostic and genuine timing-pilot decisions. Then settle the measured review budget, import actual preferences, resolve disputes and export exact reviewed sequences. Qualify that export on the GPU, start a small genuine optimizer smoke, and only then run the declared NF4 experiment and matching adapter-disabled NF4 control. Automated/human dev evaluation, frozen held-out evaluation and actual peer integration review remain open. Original checkbox counts stay 80 checked / 8 open; preparation does not close human or GPU acceptance requirements.
