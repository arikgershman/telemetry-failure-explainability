"""Prospective byte grammar for exact observed JSON, with bounded completion.

Unlike observed_json_v1, one token may cross any number of JSON boundaries.
The grammar itself selects no labels. Its conservative byte bound proves a
complete object plus EOS fits regardless of the tokenizer's segmentation.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, replace
from functools import lru_cache
import hashlib
import json
from typing import Any, Sequence

from telemetry_reasoning.eval.contracts import EvidenceItem
from telemetry_reasoning.models.prompts import Prompt
from telemetry_reasoning.schemas import FailureMode, TASK_SUBTASKS, Task, TelemetryFeature

POLICY = "observed_json_v2"
MAX_EXPLANATION_BYTES = 512
MAX_WHITESPACE_RUN = 4
MAX_EVIDENCE_ITEMS = 2
_WS = {9, 10, 13, 32}
_PUNCT = set(b"{}[]:,")


def _json(value):
    return json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(",", ":"))


class _Node:
    __slots__ = ("children", "terminal", "value")
    def __init__(self):
        self.children, self.terminal, self.value = {}, False, None


@dataclass
class _State:
    phase: str = "prefix"
    node: _Node | None = None
    mode: str | None = None
    inside_string: bool = False
    last: int | None = None
    whitespace: int = 0
    explanation_bytes: int = 0
    nonblank: bool = False
    escape: str = ""
    unicode_value: int = 0
    unicode_left: int = 0
    high_surrogate: int = 0
    utf8_left: int = 0
    utf8_value: int = 0
    utf8_minimum: int = 0
    evidence_count: int = 0
    explanation_termination: str | None = None


@dataclass
class _Vocabulary:
    text: dict[int, bytes]
    trie: _Node
    boundary_trie: _Node
    safe: tuple[tuple[int, int, bool], ...]
    sha256: str


def _insert(root, raw, value):
    node = root
    for byte in raw: node = node.children.setdefault(byte, _Node())
    # Multiple token IDs may legitimately denote the same bytes.
    node.terminal = True
    if node.value is None: node.value = []
    node.value.append(value)


def _byte_decoder():
    values = list(range(ord("!"), ord("~") + 1)) + list(range(161, 173)) + list(range(174, 256))
    characters, added = list(values), 0
    for value in range(256):
        if value not in values:
            values.append(value)
            characters.append(256 + added)
            added += 1
    return {chr(character): value for value, character in zip(values, characters)}


@lru_cache(maxsize=2)
def _vocabulary(tokenizer):
    """Recover actual ByteLevel bytes, including split UTF-8 token fragments."""
    backend = getattr(tokenizer, "backend_tokenizer", None)
    decoder = json.loads(backend.to_str()).get("decoder") if backend is not None else None
    byte_level = isinstance(decoder, dict) and decoder.get("type") == "ByteLevel"
    reverse = _byte_decoder()
    text, specials = {}, set(tokenizer.all_special_ids)
    for token in range(len(tokenizer)):
        if token in specials: continue
        if byte_level:
            symbol = backend.id_to_token(token)
            try: raw = bytes(reverse[character] for character in symbol)
            except (KeyError, TypeError): continue
        else:
            decoded = tokenizer.decode([token], skip_special_tokens=False, clean_up_tokenization_spaces=False)
            if "\ufffd" in decoded: continue
            raw = decoded.encode("utf-8")
        if raw: text[token] = raw
    singletons = {raw[0] for raw in text.values() if len(raw) == 1}
    required = set(range(32, 127)) | _WS
    if byte_level: required = set(range(256))
    if not required <= singletons:
        raise ValueError("byte grammar requires complete singleton byte fallback for its declared alphabet")
    trie, boundary, safe = _Node(), _Node(), []
    for token, raw in text.items():
        _insert(trie, raw, token)
        if all(32 <= byte <= 126 and byte not in (34, 92) for byte in raw):
            safe.append((len(raw), token, bool(raw.strip(b" "))))
        else:
            _insert(boundary, raw, token)
    digest = hashlib.sha256(b"".join(str(token).encode() + b":" + raw.hex().encode() + b";"
                                    for token, raw in text.items())).hexdigest()
    return _Vocabulary(text, trie, boundary, tuple(sorted(safe)), digest)


class ObservedResponseByteConstraint:
    """Fixed-key JSON grammar with every exact failure-side citation available.

    The explanation accepts valid UTF-8 and JSON escapes, excluding unpaired
    surrogates. JSON whitespace is allowed up to four bytes at each lexical
    boundary. Rationale content is at most 512 wire bytes; budget closure is
    reported separately from a naturally chosen closing quote. A quote exactly
    at the cap is conservatively labeled constrained closure; that label does
    not establish that the model would otherwise have continued its prose.
    """
    def __init__(self, prompt: Prompt, tokenizer: Any, eos_ids: Sequence[int] | int, max_new_tokens: int,
                 *, _byte_validation_only: bool = False):
        eos = [eos_ids] if type(eos_ids) is int else list(eos_ids)
        if (type(max_new_tokens) is not int or max_new_tokens <= 0 or
                (not _byte_validation_only and (not eos or
                    any(type(token) is not int or not 0 <= token < len(tokenizer)
                        or token not in tokenizer.all_special_ids for token in eos)))):
            raise ValueError("valid EOS IDs and a positive complete-output budget are required")
        self.tokenizer, self.eos_ids = tokenizer, tuple(sorted(set(eos)))
        self._vocab, self._tries = (None if _byte_validation_only else _vocabulary(tokenizer)), {}
        self._lengths, self._punctuation = {}, {}
        allowed_stages = {stage.value for stage in TASK_SUBTASKS[Task(prompt.payload["task"])]}
        observed, candidates = [], []
        for node in prompt.payload["subtasks"]:
            for row in node["failure_samples"]:
                stage = row["subtask"]
                if stage != node["subtask"] or stage not in allowed_stages:
                    raise ValueError("failure sample has an inconsistent task stage")
                if stage not in observed: observed.append(stage)
                for feature in TelemetryFeature:
                    item = EvidenceItem.model_validate({"subtask": stage, "timestamp": row["timestamp"],
                        "feature": feature.value, "value": row[feature.value]}).model_dump(mode="json")
                    candidates.append(_json(item))
        self.observed_subtasks = tuple(observed)
        self.evidence_candidates = tuple(dict.fromkeys(candidates))
        self._choice("prefix", [('{"predicted_failure_mode":', None)])
        self._choice("mode", [(_json(mode.value), mode.value) for mode in FailureMode if observed] + [("null", None)])
        self._choice("subtask_prefix", [(',"predicted_subtask":', None)])
        if observed: self._choice("subtask", [(_json(stage), stage) for stage in observed])
        self._choice("null", [("null", None)])
        self._choice("explanation_prefix", [(',"explanation":"', None)])
        self._choice("evidence_prefix", [(',"evidence":[', None)])
        if candidates: self._choice("evidence", [(item, None) for item in self.evidence_candidates])
        self._choice("separator", [(",", "second"), ("]", "close")])
        self._choice("close_evidence", [("]", None)])
        self._choice("ok_suffix", [(',"status":"ok"}', None)])
        self._choice("abstain_suffix", [('],"status":"abstain"}', None)])
        common = ["prefix", "mode", "subtask_prefix", "explanation_prefix", "evidence_prefix"]
        paths = [common + ["null", "abstain_suffix"]]
        if candidates:
            paths.append(common + ["subtask", "evidence", "separator", "evidence", "close_evidence", "ok_suffix"])
        # At most two whitespace gaps per structural punctuation byte, plus
        # one for each phase boundary and both ends. This deliberately double
        # counts overlapping gaps. Every regular token consumes >=1 byte.
        bounds = []
        for path in paths:
            literals = sum(self._lengths[name] for name in path)
            punctuation = sum(self._punctuation[name] for name in path)
            gaps = 2 * punctuation + len(path) + 2
            bounds.append(literals + MAX_EXPLANATION_BYTES + 1 + MAX_WHITESPACE_RUN * gaps + 1)
        self.worst_case_tokens = max(bounds)
        if self.worst_case_tokens > max_new_tokens:
            raise ValueError(f"observed_json_v2 needs at least {self.worst_case_tokens} output tokens including complete JSON and EOS; configured {max_new_tokens}")
        self._prefix, self._state = (), _State(node=self._tries["prefix"])
        self._allowed_cache = OrderedDict()

    def _choice(self, name, choices):
        root, lengths, punctuation = _Node(), [], []
        for text, value in choices:
            raw, node = text.encode("ascii"), root
            for byte in raw:
                if node.terminal: raise ValueError("grammar literals must be prefix-free")
                node = node.children.setdefault(byte, _Node())
            if node.children or node.terminal: raise ValueError("grammar literals must be distinct and prefix-free")
            node.terminal, node.value = True, value
            lengths.append(len(raw))
            # Counting punctuation inside a quoted literal only increases the bound.
            punctuation.append(sum(byte in _PUNCT for byte in raw))
        self._tries[name], self._lengths[name], self._punctuation[name] = root, max(lengths), max(punctuation)

    def _enter(self, state, phase):
        state.phase, state.node = phase, self._tries.get(phase)

    def _literal(self, state, byte):
        if state.node is None or byte not in state.node.children: raise ValueError("invalid observed JSON bytes")
        state.node = state.node.children[byte]
        if byte == 34: state.inside_string = not state.inside_string
        if not state.node.terminal: return
        phase, value = state.phase, state.node.value
        if phase == "prefix": self._enter(state, "mode")
        elif phase == "mode":
            state.mode = value
            self._enter(state, "subtask_prefix")
        elif phase == "subtask_prefix": self._enter(state, "null" if state.mode is None else "subtask")
        elif phase in ("subtask", "null"): self._enter(state, "explanation_prefix")
        elif phase == "explanation_prefix": self._enter(state, "prose")
        elif phase == "evidence_prefix": self._enter(state, "abstain_suffix" if state.mode is None else "evidence")
        elif phase == "evidence":
            state.evidence_count += 1
            self._enter(state, "separator" if state.evidence_count < MAX_EVIDENCE_ITEMS else "close_evidence")
        elif phase == "separator": self._enter(state, "evidence" if value == "second" else "ok_suffix")
        elif phase == "close_evidence": self._enter(state, "ok_suffix")
        elif phase in ("ok_suffix", "abstain_suffix"): self._enter(state, "done")
        else: raise AssertionError(phase)

    def _character(self, state, character):
        state.nonblank |= not character.isspace()

    def _prose(self, state, byte):
        if not state.escape and not state.utf8_left and byte == 34:
            if not state.nonblank: raise ValueError("explanation must contain non-whitespace content")
            state.inside_string = False
            state.explanation_termination = ("forced_budget_closure" if state.explanation_bytes == MAX_EXPLANATION_BYTES
                                             else "natural_model_choice")
            self._enter(state, "evidence_prefix")
            return
        if state.explanation_bytes >= MAX_EXPLANATION_BYTES: raise ValueError("explanation byte budget exhausted")
        state.explanation_bytes += 1
        if state.utf8_left:
            if not 128 <= byte <= 191: raise ValueError("invalid UTF-8 continuation")
            state.utf8_value = state.utf8_value * 64 + (byte & 63)
            state.utf8_left -= 1
            if not state.utf8_left:
                value = state.utf8_value
                if value < state.utf8_minimum or value > 0x10FFFF or 0xD800 <= value <= 0xDFFF:
                    raise ValueError("invalid UTF-8 scalar")
                self._character(state, chr(value))
        elif state.escape in ("unicode", "unicode_low"):
            if byte not in b"0123456789abcdefABCDEF": raise ValueError("invalid Unicode escape")
            state.unicode_value = state.unicode_value * 16 + int(chr(byte), 16)
            state.unicode_left -= 1
            if not state.unicode_left:
                value, low = state.unicode_value, state.escape == "unicode_low"
                state.escape = ""
                if low:
                    if not 0xDC00 <= value <= 0xDFFF: raise ValueError("missing low surrogate")
                    self._character(state, chr(0x10000 + ((state.high_surrogate - 0xD800) << 10) + value - 0xDC00))
                    state.high_surrogate = 0
                elif 0xD800 <= value <= 0xDBFF:
                    state.high_surrogate, state.escape = value, "surrogate_backslash"
                elif 0xDC00 <= value <= 0xDFFF: raise ValueError("unpaired low surrogate")
                else: self._character(state, chr(value))
        elif state.escape == "surrogate_backslash":
            if byte != 92: raise ValueError("missing surrogate escape")
            state.escape = "surrogate_u"
        elif state.escape == "surrogate_u":
            if byte != 117: raise ValueError("missing low surrogate escape")
            state.escape, state.unicode_value, state.unicode_left = "unicode_low", 0, 4
        elif state.escape == "escape":
            if byte == 117: state.escape, state.unicode_value, state.unicode_left = "unicode", 0, 4
            elif byte in b'"\\/bfnrt':
                self._character(state, {98: "\b", 102: "\f", 110: "\n", 114: "\r", 116: "\t"}.get(byte, chr(byte)))
                state.escape = ""
            else: raise ValueError("invalid JSON string escape")
        elif byte == 92: state.escape = "escape"
        elif 32 <= byte < 128: self._character(state, chr(byte))
        elif 194 <= byte <= 244:
            state.utf8_left = 1 if byte < 224 else 2 if byte < 240 else 3
            state.utf8_value = byte & (31 if byte < 224 else 15 if byte < 240 else 7)
            state.utf8_minimum = 128 if byte < 224 else 2048 if byte < 240 else 65536
        else: raise ValueError("invalid JSON string byte")
        remaining = MAX_EXPLANATION_BYTES - state.explanation_bytes
        required = state.utf8_left
        if state.utf8_left:
            low = state.utf8_value << (6 * state.utf8_left)
            high = low + (1 << (6 * state.utf8_left)) - 1
            low, high = max(low, state.utf8_minimum), min(high, 0x10FFFF)
            if low > high or 0xD800 <= low <= high <= 0xDFFF:
                raise ValueError("UTF-8 prefix cannot complete to a scalar")
        if state.escape in ("unicode", "unicode_low"):
            required = state.unicode_left
            low = state.unicode_value << (4 * state.unicode_left)
            high = low + (1 << (4 * state.unicode_left)) - 1
            if state.escape == "unicode_low":
                if max(low, 0xDC00) > min(high, 0xDFFF): raise ValueError("invalid low surrogate prefix")
            elif 0xDC00 <= low <= high <= 0xDFFF:
                raise ValueError("unpaired low surrogate prefix")
            elif 0xD800 <= low <= high <= 0xDBFF:
                required += 6
        elif state.escape == "surrogate_backslash": required = 6
        elif state.escape == "surrogate_u": required = 5
        elif state.escape: required = 1
        if required > remaining or (not remaining and not state.nonblank):
            raise ValueError("explanation prefix cannot finish within byte budget")

    def _byte(self, state, byte):
        if state.phase == "prose":
            self._prose(state, byte)
        else:
            whitespace_allowed = (not state.inside_string and (state.phase == "done" or state.last is None
                or state.last in b"{[:," or (state.node is not None and any(value in b"}]:," for value in state.node.children))))
            if byte in _WS and whitespace_allowed:
                if state.whitespace >= MAX_WHITESPACE_RUN: raise ValueError("JSON whitespace run exceeds declared bound")
                state.whitespace += 1
                return
            if state.phase == "done": raise ValueError("extra bytes after JSON object")
            self._literal(state, byte)
        state.last, state.whitespace = byte, 0

    def _token(self, state, token):
        if token in self.eos_ids:
            if state.phase != "done": raise ValueError("premature EOS")
            return
        if token not in self._vocab.text: raise ValueError("unknown or special grammar token")
        for byte in self._vocab.text[token]: self._byte(state, byte)

    def _walk(self, root, state, found):
        for byte, node in root.children.items():
            following = replace(state)
            try: self._byte(following, byte)
            except ValueError: continue
            if node.terminal: found.extend(node.value)
            self._walk(node, following, found)

    def _key(self, state):
        return tuple(id(value) if isinstance(value, _Node) else value for value in vars(state).values())

    def allowed_tokens(self, generated_ids):
        ids = tuple(generated_ids)
        if any(type(token) is not int for token in ids): raise ValueError("completion IDs must be integers")
        if ids[:len(self._prefix)] != self._prefix:
            self._prefix, self._state = (), _State(node=self._tries["prefix"])
        state = replace(self._state)
        try:
            for token in ids[len(self._prefix):]: self._token(state, token)
        except ValueError:
            self._prefix, self._state = (), _State(node=self._tries["prefix"])
            raise
        self._prefix, self._state = ids, state
        key = self._key(state)
        if key in self._allowed_cache:
            self._allowed_cache.move_to_end(key)
            return list(self._allowed_cache[key])
        found = []
        fast_prose = state.phase == "prose" and not state.escape and not state.utf8_left
        if fast_prose:
            remaining = MAX_EXPLANATION_BYTES - state.explanation_bytes
            for length, token, nonblank in self._vocab.safe:
                if length > remaining: break
                if state.nonblank or nonblank or length < remaining: found.append(token)
        self._walk(self._vocab.boundary_trie if fast_prose else self._vocab.trie, state, found)
        if state.phase == "done": found.extend(self.eos_ids)
        if not found: raise ValueError("grammar reached a prefix with no valid continuation")
        self._allowed_cache[key] = tuple(found)
        if len(self._allowed_cache) > 16: self._allowed_cache.popitem(last=False)
        return found

    def completion_metadata(self, generated_ids):
        self.allowed_tokens(generated_ids)
        return self._completion_metadata()

    def _completion_metadata(self):
        return {"policy": POLICY, "complete": self._state.phase == "done",
                "explanation_termination": self._state.explanation_termination,
                "explanation_wire_bytes": self._state.explanation_bytes}

    def provenance(self):
        return {"policy": POLICY, "mode_selection": "all_canonical_modes_or_abstain",
                "observed_subtasks": list(self.observed_subtasks),
                "evidence_source": "all_exact_observed_failure_sample_feature_values",
                "evidence_candidates": len(self.evidence_candidates),
                "evidence_candidates_sha256": hashlib.sha256(_json(self.evidence_candidates).encode()).hexdigest(),
                "maximum_evidence_items": MAX_EVIDENCE_ITEMS,
                "maximum_explanation_wire_bytes": MAX_EXPLANATION_BYTES,
                "maximum_json_whitespace_run": MAX_WHITESPACE_RUN,
                "explanation_alphabet": "valid_utf8_and_json_escapes_paired_surrogates",
                "token_bytes_sha256": self._vocab.sha256,
                "worst_case_tokens_including_eos": self.worst_case_tokens,
                "output_bound_proof": "maximum_emitted_bytes_plus_eos_each_regular_token_consumes_at_least_one_byte",
                "boundary_spanning_tokens": True, "repair": False,
                "at_cap_label_semantics": "conservative_budget_boundary_not_proof_model_wanted_more_text",
                "diagnosis_quality": "not_guaranteed_by_constraints"}


def validate_completion_text(prompt: Prompt, text: str, *, max_new_tokens: int) -> dict[str, Any]:
    """Independently validate saved v2 bytes without a tokenizer or ML runtime.

    Token-count/EOS and tokenizer-hash verification remain the caller's separate
    responsibilities. This replays the identical schema/value/whitespace/string
    automaton and complete-output bound, including natural versus cap closure.
    """
    if not isinstance(text, str): raise TypeError("completion text must be a string")
    grammar = ObservedResponseByteConstraint(prompt, None, [], max_new_tokens, _byte_validation_only=True)
    for byte in text.encode("utf-8"):
        grammar._byte(grammar._state, byte)
    if grammar._state.phase != "done": raise ValueError("saved byte-grammar completion is incomplete")
    return grammar._completion_metadata()
