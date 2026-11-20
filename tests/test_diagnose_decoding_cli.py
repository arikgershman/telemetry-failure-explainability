"""Bounded portable planning never opens weights or changes legacy messages."""
import importlib.util
import json
from pathlib import Path

from telemetry_reasoning.models.llm import MODEL_ID, MODEL_REVISION
from test_constrained import CharacterTokenizer

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("diagnose_cli", ROOT / "scripts/diagnose_decoding.py")
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


def test_cpu_plan_receipt_and_fresh_destination(tmp_path, monkeypatch):
    class Tokenizer(CharacterTokenizer):
        def apply_chat_template(self, messages, **kwargs):
            return {"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1]}
    monkeypatch.setattr(cli, "load_cpu_tokenizer", lambda directory: (Tokenizer(), {"model_id": MODEL_ID, "revision": MODEL_REVISION}))
    monkeypatch.setattr(cli, "HFBackend", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("weights requested")))
    config = tmp_path / "config.yaml"
    config.write_text("llm:\n  decoding_constraint: observed_json_v1\n  max_new_tokens: 4096\n")
    output = tmp_path / "plan"
    args = ["--config", str(config), "--bt", str(ROOT / "data/sample/pair_000_bt.json"), "--plan-only",
            "--output-dir", str(output), "--tokenizer-dir", str(tmp_path)]
    assert cli.main(args) == 0
    receipt = json.loads((output / "decoding_diagnostics.json").read_text())
    assert receipt["status"] == "planned" and receipt["request_count"] == 1
    assert len(receipt["requests"][0]["tokenization"]["mode_fragment_ids"]) == 6
    assert receipt["model_quality_acceptance"] is False
    assert cli.main(args) == 2
