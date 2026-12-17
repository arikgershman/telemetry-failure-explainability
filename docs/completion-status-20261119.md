# Completion implementation status

> **Historical project record.** This page describes the setup or status at that milestone. For the completed R14 evaluation and public verification steps, see the [submission README](../README.md).

Updated November 21, 2026. Execution follows the original
[plan](todo-completion-plan-20261119.md) and its immutable checkbox map. This is
an in-progress evidence ledger, not a declaration that the study is complete.
The [current progress and R05 results](progress-and-r05-results-20261121.md) now establish full development inference for every fitting request, with explicit context refusals and low diagnostic accuracy. All 99 planned review sources are real verified outputs; alternative candidates, genuine decisions, GPU-qualified training and the final study remain pending. [Integration readiness](integration-readiness-20261120.md) retains earlier implementation evidence; the [cross-agent reconciliation](continuation-reconciliation-20261120.md) records its scope.
Dataset-v2 has now passed all five certification gates and production-v2 is published;
[its evidence and context limits](dataset-v2-certification-20261120.md) do not resolve historical v1 gaps.

- Baseline preserved at commit `2948b0a` and
  `runs/completion-20261119-r01/baseline-source.tar.gz`. The full native baseline
  passed **1,358 tests, zero skipped**. Historical handoff plus v3 overlay was
  reconstructed and independently reverified after development edits.
- Real v3 smoke reverified: **24 HF requests, eight pairs, 28 Mac evaluation
  artifacts**. Every LLM response abstains; execution passes and diagnostic
  coverage is zero. Human explanation review remains incomplete.
- New proposed producer catalogue and physical acceptance implemented. Full
  50-condition calibration executed **1,000 native episodes** with 900 activated
  injections. It accepted **346 pickup and 350 transport failures** with matching
  nonempty prehistory and zero controller/physical disagreements. All 200
  excessive-speed injections physically succeeded and were rejected. This is new
  calibration evidence, not recovery of the original calibration.
- First bounded GPU diagnostic: two fresh Baseline 2 requests, both tasks, exact
  v3 prompt/completion bytes reproduced. Null was the raw top token and highest
  complete-candidate likelihood. Both explanations were forcibly closed at the
  wire limit; a raw merged JSON-boundary token was excluded. A new byte-aware
  protocol is implemented as a mechanical correction, with no improvement
  claim before evaluation.
- Exact train/dev token audit counted **4,800/4,800 requests**. At 8,192 tokens
  with 512 reserved, Baseline 2 fits 198/800 under legacy JSON and 207/800 under
  columnar serialization. No Baseline 3/main request fits either representation.
  Lossless compact serialization therefore does not resolve training or full
  native-context coverage. Every refusal remains visible.
- Human-review tooling and packets include all **24 real HF abstentions**.
  Packets require two raters; zero ratings have been supplied. Preference packet
  tooling cannot promote proposals or blank forms to genuine annotations.
- Training API qualification and strict adapter inference are implemented with CPU evidence.
  The old 64/32 GiB training profile remains unqualified for the Alienware; its
  floors have not been reduced. No genuine reviewed optimizer run exists.

Primary local receipts are under `runs/completion-20261119-r01/`: baseline
snapshots/verification, `producer-calibration-v1/verification.json`,
`gpu-diagnostics-v1/returned-diagnostics.json`, `token-budget-audit-v1.json`, and
the two `review-*` packets. Generated artifacts remain outside Git.

Original v1 certification, genuine preferences/reviews, practical GPU optimizer
qualification, adapter evaluation, method freeze, held-out study, and actual peer
integration review remain open. Test predictions remain sealed.
