#!/usr/bin/env python
"""Export blinded explanation review packets; validate and aggregate actual ratings.

Only blinded.jsonl and ratings_template.jsonl belong with reviewers. The packet
manifest and private key retain model/source identity for the analysis owner.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from telemetry_reasoning.eval.contracts import index_predictions, read_predictions
from telemetry_reasoning.eval.metrics import RubricConfig, truth_from_rows
from telemetry_reasoning.eval.review import export_explanation_packet, import_explanation_ratings
from telemetry_reasoning.io import read_metadata_csv
from telemetry_reasoning.schemas import PairedBehaviorTree


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export")
    export.add_argument("--metadata", type=Path, required=True)
    export.add_argument("--predictions", type=Path, nargs="+", required=True)
    export.add_argument("--run-manifest", type=Path, nargs="+", required=True)
    export.add_argument("--bt-dir", type=Path, required=True)
    export.add_argument("--output-dir", type=Path, required=True)
    export.add_argument("--variants", nargs="+")
    export.add_argument("--n-pairs", type=int, default=10)
    export.add_argument("--seed", type=int, default=723)
    export.add_argument("--min-raters", type=int, default=1)
    imported = commands.add_parser("import")
    imported.add_argument("--packet", type=Path, required=True)
    imported.add_argument("--ratings", type=Path, nargs="+", required=True)
    imported.add_argument("--adjudications", type=Path)
    imported.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "export":
            truth = truth_from_rows(read_metadata_csv(args.metadata))
            indexed = index_predictions(read_predictions(*args.predictions), {t.pair_id for t in truth})
            views, inputs = {}, [args.metadata, *args.predictions]
            for record in truth:
                path = args.bt_dir / f"pair_{record.pair_id}_bt.json"
                tree = PairedBehaviorTree.model_validate_json(path.read_bytes())
                if tree.metadata.pair_id != record.pair_id or tree.metadata.task.value != record.task:
                    raise ValueError("BT identity disagrees with metadata")
                views[record.pair_id] = tree.to_failure_only()
                inputs.append(path)
            result = export_explanation_packet(truth, indexed, args.variants or indexed.variants,
                args.output_dir, source_files=inputs, run_files=args.run_manifest, views=views,
                config=RubricConfig(n_pairs=args.n_pairs, seed=args.seed), min_raters=args.min_raters)
        else:
            if args.output.exists() or args.output.is_symlink():
                raise ValueError("review report must be a fresh path")
            result = import_explanation_ratings(args.packet, args.ratings, adjudications_path=args.adjudications)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as handle:
                handle.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"explanation-review error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({key: result[key] for key in ("packet_id", "n_items", "review_status", "explanation_review_complete")
                      if key in result}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
