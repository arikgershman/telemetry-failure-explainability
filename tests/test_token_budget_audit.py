"""Every selected record remains visible, including oversized/error inputs."""
import importlib.util
import json
from pathlib import Path

import pytest

from telemetry_reasoning.models.prompt_serialization import COLUMNAR, LEGACY
from telemetry_reasoning.models.prompts import build_prompt
from telemetry_reasoning.schemas import Task
from test_prompts import computed, synthetic_tree

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("budget_audit", ROOT / "scripts/audit_token_budgets.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class Counter:
    eos_token_id = 0
    def __call__(self, text, **kwargs): return {"input_ids": list(text.encode())}
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, **kwargs):
        text = "".join(f"<{item['role']}>" + item["content"] + "<END>" for item in messages)
        if add_generation_prompt: text += "<assistant>"
        if not tokenize: return text
        ids = list(text.encode())
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


def test_missing_oversized_inputs_remain_and_test_is_never_opened(tmp_path):
    tree = computed(synthetic_tree(Task.PICK_UP_OBJECT, 1))
    pair = tree.metadata.pair_id
    directory = tmp_path / "pick_up_object/enriched-bt"
    directory.mkdir(parents=True)
    (directory / f"pair_{pair}_bt.json").write_text(tree.model_dump_json())
    selected = {"task": "pick_up_object", "pair_id": pair, "initial_condition_id": "1"}
    manifest = {"splits": {"train": [selected], "dev": [{**selected, "pair_id": "missing", "initial_condition_id": "2"}],
                           "test": [{**selected, "pair_id": "sealed", "initial_condition_id": "3"}]}}
    report = audit.audit_prompts(tmp_path, manifest, Counter(), context_tokens=100, reserved_output_tokens=50)
    assert report["intended_requests"] == len(report["rows"]) == 12
    assert len([row for row in report["rows"] if row["status"] == "counted"]) == 6
    assert len([row for row in report["rows"] if row["status"] == "input_error"]) == 6
    assert not any(row["fits"] for row in report["rows"])
    assert all(row["pair_id"] != "sealed" for row in report["rows"])
    assert len(report["inputs"]) == 1
    with pytest.raises(ValueError, match="train/dev"):
        audit.audit_prompts(tmp_path, manifest, Counter(), splits=("test",))
    manifest["splits"]["dev"][0]["initial_condition_id"] = "1"
    with pytest.raises(ValueError, match="crosses"):
        audit.audit_prompts(tmp_path, manifest, Counter())


def test_complete_preference_lengths_include_chat_boundary_and_appended_eos():
    tokenizer = Counter()
    prompt = build_prompt(computed(synthetic_tree(Task.PICK_UP_OBJECT, 1)), "baseline_2", serialization=COLUMNAR)
    row = {"prompt": prompt.messages, "chosen": [{"role": "assistant", "content": "short"}],
           "rejected": [{"role": "assistant", "content": "much longer choice"}]}
    lengths = audit.training_lengths(tokenizer, row, 100)
    prefix = tokenizer.apply_chat_template(prompt.messages, tokenize=False, add_generation_prompt=True)
    assert lengths["prompt_tokens"] == len(prefix.encode())
    assert lengths["chosen_completion_tokens"] == len("short<END>".encode()) + 1
    assert lengths["rejected_completion_tokens"] == len("much longer choice<END>".encode()) + 1
    assert lengths["maximum_total_tokens"] == lengths["rejected_total_tokens"]
    assert not lengths["fits"]
