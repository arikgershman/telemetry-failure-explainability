# Original dataset-v1 evidence request (unsent)

> **Historical project record.** This page describes the setup or status at that milestone. For the completed R14 evaluation and public verification steps, see the [submission README](../README.md).

The [GitHub release](https://github.com/arikgershman/telemetry-failure-explainability/releases/tag/dataset-v1)
was checked on November 19. Its three asset SHA-256 digests match the local archive
and the two published clock sidecars. The archive contains 2,000 traces, two
metadata CSVs, two diagnostic JSONL files and two summaries. It does not contain
the original calibration outputs, runtime inventory, source snapshot, or terminal
object measurements. Both published clock sidecars say
`clock_alignment_source=verified_nominal_replay`; this cannot establish the
injected episodes' independently recorded clock origins.

Please provide original files if retained, and identify anything never saved:

- Calibration candidate inputs, results CSVs/JSON and selection thresholds for
  both tasks, including exact activation delays and units.
- The generation command, seed/spread/configuration, exact generator source
  snapshot or commit plus dirty patch/files, and scene/model/asset bytes or hashes.
- Python, MuJoCo, NumPy and OS/package versions used during generation.
- For each task-local pair and nominal/injected run: original telemetry origin,
  activation timing, independent terminal object position/velocity, and the
  original capture record that binds these measurements to the trace.

A tag or a newly reconstructed environment is useful recovery context, but must
be labeled retrospective. Please keep original bytes unchanged. New imported
evidence binds both paired trace hashes plus metadata/diagnostics and preserves
each original sidecar byte-for-byte. Representative exact replay must pass before
full replay; the current replay already records mismatches and is not rerun at
full scale in the same disproven environment.

For new sidecar exchange, `scripts/import_producer_records.py --help` documents
the importer. The JSON contract is in `sim/producer_records.py`; historical
materials with other formats should be adapted explicitly while retaining the
original files and their origin, rather than relabeled as generation-time data.

No message has been sent to another group member by the agent.
