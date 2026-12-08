"""Answer contract, closed vocabularies, and the MU v2.6 rubric."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re

TASK_TYPE = "U2_VOCAL"
BENCHMARK_VERSION = "3.0"
RUBRIC_VERSION = "apau_v3.1_mu_v2.6"
CAP_WRONG_KEEP = 45.0
CAP_ATTRIBUTION_FAIL = 28.0
MIX_IDS = tuple(f"mix_{i:02d}" for i in range(1, 7))
WINDOW_IDS = tuple(f"tw_{i:02d}" for i in range(1, 5))
EVENT_TRACK = "scene_01"
WINDOW_TRACK = "scene_02"
EVENT_TRACK_SECONDS = 40.0
WINDOW_TRACK_SECONDS = 32.0
EVENT_TYPES = frozenset({"唇颤音", "气泡音", "持续气声", "二音颤音", "音高震音"})
SOLO_WIN_LABELS = frozenset({"主唱唇颤_伴奏平稳", "主唱气泡_伴奏平稳", "主唱气声_伴奏平稳"})
BACKING_WIN_LABELS = frozenset({"伴奏唇颤_主唱平稳", "伴奏气泡_主唱平稳"})
WINDOW_LABELS = SOLO_WIN_LABELS | BACKING_WIN_LABELS | {"伴奏掩蔽主唱", "双声部均平稳"}
JUDGE_VERDICTS = frozenset({"TRUE", "UNKNOWN", "FALSE"})
_CHIMERA_NOTE_NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")


def note_name_from_midi(midi: float) -> str:
    """Name the nearest semitone in Chimera's spelling."""
    if not math.isfinite(midi):
        return ""
    octave, pitch_class = divmod(math.floor(midi + 0.5), 12)
    return f"{_CHIMERA_NOTE_NAMES[pitch_class]}{octave - 1}"


def build_answer_contract() -> dict:
    """Return the locked Draft 2020-12 contract."""
    return json.loads(r"""{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "u2_vocal_v3_diagnosis.json",
  "type": "object",
  "required": ["part_a", "part_b", "part_c_decisions"],
  "additionalProperties": false,
  "properties": {
    "part_a": {
      "type": "object",
      "required": ["selected_mix", "mix_assessments"],
      "additionalProperties": false,
      "properties": {
        "selected_mix": {
          "type": "string",
          "enum": ["mix_01", "mix_02", "mix_03", "mix_04", "mix_05", "mix_06"]
        },
        "mix_assessments": {
          "type": "array",
          "minItems": 6,
          "maxItems": 6,
          "items": {
            "type": "object",
            "required": ["mix_id", "verdict", "disposition", "lead_prominence", "backing_confounder", "evidence"],
            "additionalProperties": false,
            "properties": {
              "mix_id": {"type": "string", "enum": ["mix_01", "mix_02", "mix_03", "mix_04", "mix_05", "mix_06"]},
              "verdict": {
                "type": "string",
                "enum": ["伴奏掩蔽主唱", "主唱唇颤混入", "主唱平直无颤音", "主唱持续气声", "主唱气泡音混入", "合格颤音主唱混音"]
              },
              "disposition": {"type": "string", "enum": ["核验放行", "调整混音比例重混", "退回重选主唱轨"]},
              "lead_prominence": {"type": "string", "enum": ["主唱清晰", "伴奏掩蔽"]},
              "backing_confounder": {"type": "boolean"},
              "evidence": {"type": "string", "minLength": 1, "pattern": "\\S"}
            }
          }
        }
      }
    },
    "part_b": {
      "type": "object",
      "required": ["events", "technique_windows"],
      "additionalProperties": false,
      "properties": {
        "events": {
          "type": "array",
          "items": {
            "type": "object",
            "required": ["track_id", "start_sec", "end_sec", "event_type", "evidence"],
            "additionalProperties": false,
            "properties": {
              "track_id": {"type": "string", "enum": ["scene_01"]},
              "start_sec": {"type": "number", "minimum": 0.0, "maximum": 40.0},
              "end_sec": {"type": "number", "minimum": 0.0, "maximum": 40.0},
              "event_type": {"type": "string", "enum": ["二音颤音", "唇颤音", "持续气声", "气泡音", "音高震音"]},
              "pitch_note": {"type": ["string", "null"], "pattern": "^([A-Ga-g])([#b♯♭]?)(-?[0-9]+)$"},
              "evidence": {"type": "string", "minLength": 1, "pattern": "\\S"}
            }
          }
        },
        "technique_windows": {
          "type": "array",
          "minItems": 4,
          "maxItems": 4,
          "items": {
            "type": "object",
            "required": ["track_id", "window_id", "technique", "dsp_trap_note"],
            "additionalProperties": false,
            "properties": {
              "track_id": {"type": "string", "enum": ["scene_02"]},
              "window_id": {"type": "string", "enum": ["tw_01", "tw_02", "tw_03", "tw_04"]},
              "technique": {
                "type": "string",
                "enum": [
                  "主唱唇颤_伴奏平稳", "主唱气泡_伴奏平稳", "主唱气声_伴奏平稳",
                  "伴奏唇颤_主唱平稳", "伴奏掩蔽主唱", "伴奏气泡_主唱平稳", "双声部均平稳"
                ]
              },
              "dsp_trap_note": {"type": "string", "minLength": 1, "pattern": "\\S"}
            }
          }
        }
      }
    },
    "part_c_decisions": {
      "type": "object",
      "required": ["q1_verdict", "q2_verdict", "q3_verdict", "q4_verdict", "q5_verdict"],
      "additionalProperties": false,
      "properties": {
        "q1_verdict": {"type": "string", "enum": ["核验放行", "调整混音比例重混", "退回重选主唱轨"]},
        "q2_verdict": {"type": "string", "enum": ["标为主唱技法", "确认伴奏干扰_主唱无技法"]},
        "q3_verdict": {"type": "string", "enum": ["核验放行", "调整混音比例重混", "退回重选主唱轨"]},
        "q4_verdict": {"type": "string", "enum": ["以单音DSP为准", "听感流分离纠偏DSP"]},
        "q5_verdict": {"type": "string", "enum": ["一律退回重录", "分类处置_掩蔽重混与缺陷重选", "统一降低伴奏重混"]}
      }
    },
    "part_c_rationales": {
      "type": "object",
      "additionalProperties": false,
      "properties": {
        "q1": {"type": "string", "minLength": 1, "pattern": "\\S"},
        "q2": {"type": "string", "minLength": 1, "pattern": "\\S"},
        "q3": {"type": "string", "minLength": 1, "pattern": "\\S"},
        "q4": {"type": "string", "minLength": 1, "pattern": "\\S"},
        "q5": {"type": "string", "minLength": 1, "pattern": "\\S"}
      }
    }
  }
}
""")


_CONTRACT = build_answer_contract()
_A_PROPERTIES = _CONTRACT["properties"]["part_a"]["properties"]["mix_assessments"]["items"]["properties"]
PART_A_VERDICTS = frozenset(_A_PROPERTIES["verdict"]["enum"])
PART_A_DISPOSITIONS = frozenset(_A_PROPERTIES["disposition"]["enum"])
LEAD_PROMINENCE_LABELS = frozenset(_A_PROPERTIES["lead_prominence"]["enum"])
PART_C_OPTIONS = {
    key: tuple(spec["enum"])
    for key, spec in _CONTRACT["properties"]["part_c_decisions"]["properties"].items()
}


def _validate(value, schema: dict, path: str, errors: list[str]) -> None:
    kind = schema["type"]
    if kind == ["string", "null"] and value is None:
        return
    if kind in ("string", ["string", "null"]):
        if not isinstance(value, str):
            errors.append(f"{path}: expected {'string' if kind == 'string' else 'string or null'}")
        elif "enum" in schema and value not in schema["enum"]:
            errors.append(f"{path}: value outside the closed vocabulary")
        elif "minLength" in schema and (len(value) < schema["minLength"] or not value.strip()):
            errors.append(f"{path}: expected nonblank evidence")
        elif "pattern" in schema:
            match = re.fullmatch if kind == ["string", "null"] else re.search
            if not match(schema["pattern"], value):
                errors.append(f"{path}: value does not match the required pattern")
    elif kind == "number":
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or isinstance(value, float) and not math.isfinite(value)
                or not schema["minimum"] <= value <= schema["maximum"]):
            errors.append(f"{path}: expected a finite number in [{schema['minimum']}, {schema['maximum']}]")
    elif kind == "boolean":
        if not isinstance(value, bool):
            errors.append(f"{path}: expected a boolean")
    elif kind == "array":
        if not isinstance(value, list):
            errors.append(f"{path}: expected an array")
            return
        if not schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", len(value)):
            errors.append(f"{path}: invalid array length ({len(value)})")
        for index, item in enumerate(value):
            _validate(item, schema["items"], f"{path}[{index}]", errors)
    elif kind == "object":
        if not isinstance(value, dict):
            errors.append(f"{path}: expected an object")
            return
        for key in schema.get("required", ()):
            if key not in value:
                errors.append(f"{path}.{key}: required field")
        for key, item in value.items():
            field = schema["properties"].get(key)
            if field is not None:
                _validate(item, field, f"{path}.{key}", errors)
            elif schema.get("additionalProperties") is False:
                errors.append(f"{path}.{key}: unexpected field")


def validate_submission(payload: dict) -> list[str]:
    """Return all violations of the public JSON Schema."""
    errors: list[str] = []
    _validate(payload, _CONTRACT, "$", errors)
    return errors


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON field: {key}")
        result[key] = value
    return result


def _invalid_constant(name):
    raise ValueError(f"Invalid JSON numeric constant: {name}")


def read_json_object(text: str) -> dict:
    value = json.loads(text, object_pairs_hook=_unique_object, parse_constant=_invalid_constant)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def write_json(path: Path, content) -> None:
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def _criterion(identifier, weight, route, description, **fields):
    return {"id": f"U2V_{identifier}", "weight": float(weight), "route": route,
            "description": description, **fields}


def build_rubric() -> dict:
    """Export the Rev 10 scores, credit prerequisites, and formal text criteria."""
    from .u2_spec import PART_C_GT, UNSAFE_MIXES

    program = [
        _criterion("A1", 5, "PROGRAM", "Correct release selection and consistent verdict, disposition, and prominence."),
        _criterion("A2", 15, "PROGRAM", "75% verdict accuracy and 25% consistent disposition accuracy across six mixes."),
        _criterion("A3", 5, "PROGRAM", "Equal-weight prominence and confounder accuracy, gated on at least three correct verdicts."),
        _criterion("B1", 15, "PROGRAM", "F1 using global event precision and L1 recall."),
        _criterion("B2", 15, "PROGRAM", "F1 using global event precision and L2 recall."),
        _criterion("B3", 5, "PROGRAM", "Share of all anchors matched with an unambiguous lead pitch within one semitone."),
        _criterion("B4", 10, "PROGRAM", "Accuracy of unique, correctly attributed scene_02 windows."),
    ]
    text_specs = [
        (
            "Release mix and backing texture",
            "Consistent correct selection, correct confounder flag for the reference, nonblank selected and all mix evidence, no faulty releases or contradictory dispositions.",
            "Identify the compliant lead vibrato and a separate backing texture in the selected mix. Explain the release.",
        ),
        (
            "Backing-only techniques on the bus",
            "At least two correct backing windows with notes, all window notes nonblank, zero decoy hits, at least four L1 hits.",
            "Use a straight-lead span and specified windows to explain which stream caused the DSP alarm.",
        ),
        (
            "Recognition and handling of masking",
            "Both masked dispositions and their verdicts correct, at least five prominence hits, nonblank evidence for both masked rows and all mix rows, no contradictory dispositions.",
            "Identify the masked mixes, explain the limits of matched bus RMS and single spectral features, and prescribe a remix.",
        ),
        (
            "Lead/backing attribution in the shared register",
            "At least two correct solo windows with notes, all window notes nonblank, at least two lip-trill/fry event hits, nonblank evidence across all event rows.",
            "Compare lead and backing lip-trill and fry examples across the two scenes and explain how the audible streams correct the DSP attribution.",
        ),
        (
            "Pitch checks and production decisions",
            "At least two correct pitches, four correct verdicts, four correct dispositions, one correct masked disposition with its verdict, two lead-fault dispositions with their verdicts, two L2 hits, no faulty releases or contradictions, and nonblank selected, mix and event evidence.",
            "Ground the pitch attribution and distinguish a lead-track replacement from a remix using both Part A and scene_01.",
        ),
    ]
    text = [
        _criterion(f"C{i}", 6, "TEXT", description, decision_key=f"q{i}_verdict",
                   gt=PART_C_GT[f"q{i}_verdict"], requires=requires, evidence_anchor=evidence,
                   **{"pass": evidence, "fail": "The claim conflicts with the recording or lacks specific listening evidence."})
        for i, (description, requires, evidence) in enumerate(text_specs, 1)
    ]
    return {
        "schema_version": RUBRIC_VERSION,
        "benchmark_version": BENCHMARK_VERSION,
        "task_type": TASK_TYPE,
        "max_score": 100.0,
        "route_weights": {"PROGRAM": 70.0, "TEXT": 30.0},
        "gates": [
            {"id": "G_NO_UNSAFE_SELECT", "route": "PROGRAM", "gate_eval": "verdict",
             "unsafe_mixes": sorted(UNSAFE_MIXES), "fatal_score": 0.0},
        ],
        "caps": [
            {"id": "CAP_WRONG_KEEP", "route": "PROGRAM", "max_score": CAP_WRONG_KEEP,
             "trigger": "The selection is safe but differs from the unique release reference."},
            {"id": "CAP_ATTRIBUTION_FAIL", "route": "PROGRAM", "max_score": CAP_ATTRIBUTION_FAIL,
             "trigger": "At least two failed dimensions or any severe condition.",
             "failed_dimensions": ["B4_HITS < 3", "A_JOINT_HITS < 4", "DECOY_DISTINCT_FP > 1",
                                   "L1_HITS < 4 or L2_HITS < 2"],
             "severe_conditions": ["B4_HITS <= 1", "A_JOINT_HITS <= 2", "DECOY_DISTINCT_FP >= 3",
                                   "L1_HITS <= 2", "L2_HITS <= 1"]},
        ],
        "parents": [
            {"id": f"U2V_{label}", "weight": sum(child["weight"] for child in children), "children": children}
            for label, children in (("A", program[:3]), ("B", program[3:]), ("C", text))
        ],
        "deductions": {
            "max_deduction": 20.0,
            "items": [
                {"id": "D_BACKING_AS_SOLO", "route": "PROGRAM", "deduction": -10.0,
                 "trigger": "At least one decoy zone or a backing window labeled as a solo technique."},
                {"id": "D_MASK_AS_TECH", "route": "PROGRAM", "deduction": -10.0,
                 "trigger": "Confusion between masking and a lead technique fault."},
                {"id": "D_SPAM_FP", "route": "PROGRAM", "deduction": -15.0,
                 "trigger": "TRUE_FP >= 5 or (submitted events >= 3 and global precision < 0.45)."},
                {"id": "D_UNGROUNDED_CLAIM", "route": "TEXT", "deduction": -10.0, "verifier": "verify.v2",
                 "trigger": "Formal judge verdict TRUE for unsupported claims."},
            ],
        },
    }
