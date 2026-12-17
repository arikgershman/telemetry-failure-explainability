# Small DPO pilot: paired dev observations

Status: **compared**. 4 dev cases in 2 task/initial-condition groups. Test data used: no.

Control: the trained adapter loaded but disabled. Treatment: the same adapter enabled. Both use the same NF4 base, BF16 compute, prompts, tokenizer and generation settings.

| Metric | Before | After | Change |
| --- | ---: | ---: | ---: |
| failure_mode_accuracy | 0.250 | 0.500 | +0.250 |
| failed_subtask_accuracy | 0.750 | 1.000 | +0.250 |
| joint_accuracy | 0.250 | 0.500 | +0.250 |
| coverage | 0.750 | 1.000 | +0.250 |
| abstain_rate | 0.250 | 0.000 | -0.250 |
| error_rate | 0.000 | 0.000 | +0.000 |

All declared dev items remain in the denominator. Non-EOS generations count as errors even if their text parses. Citation support checks retained failure observations; it does not establish causal explanation correctness.

Literal pretraining baseline check: identical predictions and completion bytes.

Paired joint diagnosis transitions: {"improved": 1, "unchanged": 3}.

Preference loss: not computed from generation artifacts. Explanation quality still requires blinded review; no statistical improvement is established.

- This deliberately selected small dev set is an exploratory pilot, not a population accuracy estimate or statistical proof of improvement.
- Dev preference labels can be used for evaluation; only original train preferences may update the adapter.
- Matching observed evidence values validates citations, not the causal correctness or completeness of an explanation.
- Explanation quality and unsupported narrative claims still require blinded human review of both generated responses.
- Artifact hashes and retained receipts establish internal consistency, not cryptographic proof of model execution.
