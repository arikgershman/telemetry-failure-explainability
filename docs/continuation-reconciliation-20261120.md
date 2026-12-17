# Cross-agent implementation reconciliation — November 20, 2026

> **Historical project record.** This page describes the setup or status at that milestone. For the completed R14 evaluation and public verification steps, see the [submission README](../README.md).

The original completion plan and JSON checkbox map remain the acceptance baseline. The additional Antigravity plan was read from the user's supplied local path. Its preferences are carried forward: lossless columnar inputs; a separately qualified NF4/BF16 QLoRA candidate; real human annotations; and user-executed, checksummed Alienware runbooks. No direct SSH execution is used for this continuation.

The incoming checkout at `00fb97a` was preserved before edits in `runs/continuation-20261120-r02/incoming-source.tar.gz`, with a 247-file SHA-256 inventory. Prior implementation commits, original dataset-v1, historical GPU runs, model caches, and blank review packets were retained.

## Evidence reconciled

- Dataset-v2 contains 1,000 newly recorded accepted pairs, with 50 conditions/task and 125 examples of each of four released modes/task. Representative replay preceded full replay. Full replay records 1,190 fresh executions of 595 unique inputs and 2,000 matching run records, with no mismatches. Independent handoff verification with `--require-certified` passed again during this continuation. All five gates pass. See [v2 certification](dataset-v2-certification-20261120.md).
- Production-v2 contains 1,000 enriched BTs, with dev-only compression selection bound to the new manifest. This does not certify historical v1. V1 still lacks transferred original calibration files, verified original runtime versions, generation-time injected clock origins, and exact terminal-step measurements.
- The actual two-request GPU diagnostic does **not** establish that masking caused abstention. Null was the raw top token and highest complete-candidate likelihood in both measured cases. Excluded merged boundary tokens and forced explanation closure establish mechanical restrictions. Grammar repair needs new GPU comparison before any quality claim.
- At context 65,536 with 2,048 tokens reserved, lossless v2 main prompts fit for 617/700 train pairs and 89/100 dev pairs. This is inference prompt coverage, not proof that complete chosen/rejected training sequences or GPU operations fit. The test split has not been used for model/method selection or predictions.
- The user authorized fitting preference pairs within existing groups, with incomplete group coverage reported. The prospective cohort has 80 train and 19 dev pairs across ten original groups. Nine groups are complete; the transport dev group contributes 9/10 pairs. It is not reviewed data or a qualified training cohort. Reviewer timing and the measured GPU ceiling can require a smaller prospectively declared packet.

## Corrections made at integration boundaries

- Fixed malformed evaluation-manifest handling; a public CLI now reports a validation error instead of a traceback.
- Protocol comparison permits the declared decoder/parser changes while checking other config settings, source hashes, input bytes, tokenizer and actual runtime. Unconstrained longest-request qualification preserves independently reproduced parse failures and explicitly qualifies raw execution only.
- QLoRA qualification and training now use consistent engine/runtime hashes. Cached reference log-probabilities are recorded with tokenization, model and precision bindings. The synthetic length probe computes real frozen references and requires a nonzero gradient and actual update; fixed arbitrary reference scores could otherwise produce a saturated zero-gradient probe.
- Added a versioned `observed_json_v2` training response encoding. Historical canonical exports remain unchanged. JSON key order, exact citations and explanation limits must be compatible with the declared output protocol before weights load. Full reviewed prompts are reconstructed against the inference template without altering bytes.
- The QLoRA launcher verifies its measured qualification, supports the declared inference config and transferred tokenizer, checks frozen/reference invariance and save/reload, and emits a self-verified AdapterSpec. CPU tests establish plumbing and loss equivalence; NF4 kernels and this Alienware training configuration remain GPU-unqualified.
- Review workbooks handle every candidate ordering and allocate each item to the packet's required number of raters. Reviewer-visible file hashes, item hashes, template bindings and safe identities are checked without opening private keys. No human ratings are supplied by these changes.
- Paired comparisons retain the full cohort, add common-fitting and both-answered secondary denominators, and default to the frozen evaluation bootstrap configuration. The prospective study config uses 1,000 repeats.

## Validation and remaining gates

The incoming suite ran 1,612 passing tests, 21 skipped, and one malformed-manifest failure. Targeted regressions cover the corrections. One development-time full-suite attempt correctly rejected an integration smoke because implementation files changed during its execution; that attempt is not accepted evidence. Final native tests, tiny training-engine checks and fresh integration jobs are run against an immutable source snapshot.

New real GPU inference, the practical QLoRA ceiling/qualification, genuine preference decisions and explanation ratings, reviewed-data training, matched adapter evaluation, method freeze, held-out results and actual peer review remain pending. No checkbox for these outcomes is closed by implementation, synthetic probes, or preparation of a runbook.
