"""U2 submission and ground-truth formats, with the MU v2.6 rubric export."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

from . import v22_spec as v22
from typing import Any

TAKE_VERDICTS = {"合格混声", "声带挤卡", "漏气假声", "重鼻音泄漏", "换声断层", "支撑不足偏虚"}
TAKE_DISPOSITIONS = {"保留交付", "后期可修", "必须重录"}
EVENT_POINT_TYPES = {"换声断层"}
EVENT_INTERVAL_TYPES = {"声带挤卡", "气息塌陷漏气", "鼻音泄漏", "音准失稳"}
EVENT_TYPES = EVENT_POINT_TYPES | EVENT_INTERVAL_TYPES
VOWEL_LABELS = {"AH", "EE", "EH", "OH", "OO"}
PART_C_VERDICTS = {
    f"q{i}_verdict": {"听感纠偏LPC", "以LPC为准"} if i == 4 else TAKE_DISPOSITIONS
    for i in range(1, 6)
}
TAKE_IDS = tuple(f"take_{i:02d}" for i in range(1, 7))
TRACK_IDS = ("phrase_01", "phrase_02")
UNSAFE_VERDICTS = {"声带挤卡", "换声断层"}

CHECK_POINTS = {
    "U2_A1": 15.0, "U2_A2": 15.0, "U2_A3": 10.0,
    "U2_B1": 10.0, "U2_B2": 10.0, "U2_B3": 5.0, "U2_B4": 5.0,
    **{f"U2_C{i}": 6.0 for i in range(1, 6)},
}
CAPS = {"CAP_WRONG_SELECT": 55.0, "CAP_L1_MISS": 45.0}
DEDUCTIONS = {"D_BREATHY_AS_GRIT": 10.0, "D_DECOY_FP": 10.0, "D_SPAM_FP": 15.0, "D_DSP_OVERCLAIM": 10.0}
DEDUCTION_CAP = 20.0
GATE_ID = "G_NO_UNSAFE_SELECT"

_PITCH_CLASS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_NOTE_NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
_NOTE = re.compile(r"([A-Ga-g])([#b]?)(-?[0-9]{1,2})")


def midi_from_note_name(note: str) -> float | None:
    """Convert a note name to MIDI (C4 = 60), returning None for an invalid name."""
    match = _NOTE.fullmatch(note.strip()) if isinstance(note, str) else None
    if match is None:
        return None
    letter, accidental, octave = match.groups()
    return float(12 * (int(octave) + 1) + _PITCH_CLASS[letter.upper()] + {"": 0, "#": 1, "b": -1}[accidental])


def note_name_from_midi(midi: float) -> str:
    """Name the nearest semitone, in Chimera's spelling."""
    if not math.isfinite(midi):
        return ""
    octave, pitch_class = divmod(math.floor(midi + 0.5), 12)
    return f"{_NOTE_NAMES[pitch_class]}{octave - 1}"


@dataclass(frozen=True)
class TakeAssessment:
    take_id: str
    verdict: str
    disposition: str
    drive_rank: int
    breathiness_rank: int
    grit_severity: int = 1
    evidence: str = ""


@dataclass(frozen=True)
class Event:
    track_id: str
    start_sec: float
    end_sec: float
    event_type: str
    pitch_note: str = ""
    severity: int = 1
    evidence: str = ""

    @property
    def duration(self) -> float:
        return self.end_sec - self.start_sec

    @property
    def center(self) -> float:
        return self.start_sec + self.duration / 2.0


@dataclass(frozen=True)
class GroundTruthEvent(Event):
    difficulty: str = "L1"
    event_id: str = ""
    anchor_id: str = ""


@dataclass(frozen=True)
class Decoy:
    track_id: str
    start_sec: float
    end_sec: float
    decoy_type: str = ""


@dataclass(frozen=True)
class HighNoteVowel:
    track_id: str
    window_id: str
    perceived_vowel: str
    lpc_trap_note: str = ""


@dataclass(frozen=True)
class PartAGroundTruth:
    selected_take: str
    take_assessments: list[TakeAssessment]
    unsafe_takes: frozenset[str]


@dataclass(frozen=True)
class PartCAnchor:
    anchor_id: str
    verdict: str
    requires_spec: Any
    q: str
    gt: Any
    pass_text: str
    fail_text: str

    @property
    def check_id(self) -> str:
        return f"U2_C{self.anchor_id[1:]}"

    @property
    def requirement_id(self) -> str:
        return f"{self.check_id}_REQUIRES"


@dataclass(frozen=True)
class U2Payload:
    selected_take: str
    take_assessments: list[TakeAssessment]
    events: list[Event]
    high_note_vowels: list[HighNoteVowel]
    part_c_decisions: dict[str, str]


@dataclass(frozen=True)
class U2GroundTruth:
    part_a: PartAGroundTruth
    events: list[GroundTruthEvent]
    optional_events: list[Event]
    decoys: list[Decoy]
    vowels: list[HighNoteVowel]
    anchors: list[PartCAnchor]


def _reject_constant(token: str) -> None:
    raise ValueError(f"Invalid JSON number {token}")


def _json_object(pairs: list[tuple[str, Any]]) -> dict:
    data: dict = {}
    for key, value in pairs:
        if key in data:
            raise ValueError(f"Duplicate JSON key {key!r}")
        data[key] = value
    return data


def _json_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        _reject_constant(token)
    return value


def strict_json(text: str) -> Any:
    return json.loads(text, parse_constant=_reject_constant, parse_float=_json_float, object_pairs_hook=_json_object)


def load_json_or_report(path: str | Path) -> Any:
    """Read JSON or the fenced JSON block immediately below 定量结果 in Markdown."""
    file = Path(path)
    raw = file.read_text(encoding="utf-8-sig")
    if file.suffix.lower() != ".json":
        fence = "\x60{3,}"
        pattern = (
            rf"^[^\r\n\x60]*定量结果[^\r\n\x60]*\r?\n"
            rf"(?:[ \t]*\r?\n)*[ \t]*(?P<fence>{fence})[ \t]*json[ \t]*\r?\n"
            r"(?P<json>.*?)\r?\n[ \t]*(?P=fence)[ \t]*$"
        )
        blocks = list(re.finditer(pattern, raw, re.IGNORECASE | re.MULTILINE | re.DOTALL))
        if not blocks:
            raise ValueError("Missing 定量结果 fenced JSON block")
        raw = blocks[-1]["json"]
    return strict_json(raw)


def _object(value: Any, field: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be an object")
    return value


def _list(value: Any, field: str) -> list:
    if not isinstance(value, list):
        raise ValueError(f"{field} must be a list")
    return value


def _string(value: Any, field: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or (not allow_empty and not value.strip()):
        raise ValueError(f"{field} must be a {'string' if allow_empty else 'non-empty string'}")
    return value.strip()


def _enum(value: Any, field: str, options: set[str] | tuple[str, ...]) -> str:
    label = _string(value, field)
    if label not in options:
        raise ValueError(f"{field} has unknown value {label!r}")
    return label


def _integer(value: Any, field: str, maximum: int) -> int:
    if type(value) is not int or not 1 <= value <= maximum:
        raise ValueError(f"{field} must be an integer in [1, {maximum}]")
    return value


def _time(value: Any, field: str) -> float:
    if type(value) not in (int, float) or value < 0:
        raise ValueError(f"{field} must be a finite, nonnegative number")
    try:
        number = float(value)
    except OverflowError:
        number = math.inf
    if not math.isfinite(number):
        raise ValueError(f"{field} must be a finite, nonnegative number")
    return number


def _times(row: dict) -> tuple[float, float]:
    start = _time(row.get("start_sec"), "start_sec")
    end = _time(row.get("end_sec"), "end_sec")
    if end < start:
        raise ValueError("end_sec must be >= start_sec")
    return start, end


def _assessment(row: dict, take_ids: set[str]) -> TakeAssessment:
    return TakeAssessment(
        take_id=_enum(row.get("take_id"), "take_id", take_ids),
        verdict=_enum(row.get("verdict"), "verdict", TAKE_VERDICTS),
        disposition=_enum(row.get("disposition"), "disposition", TAKE_DISPOSITIONS),
        drive_rank=_integer(row.get("drive_rank"), "drive_rank", len(take_ids)),
        breathiness_rank=_integer(row.get("breathiness_rank"), "breathiness_rank", len(take_ids)),
        grit_severity=_integer(row.get("grit_severity"), "grit_severity", 5),
        evidence=_string(row.get("evidence", ""), "evidence", allow_empty=True),
    )


def _event(row: dict, *, reference: bool = False, optional: bool = False) -> Event:
    start, end = _times(row)
    track = row.get("track_id", "")
    if track or not optional:
        track = _enum(track, "track_id", TRACK_IDS)
    kind = _enum(row.get("event_type"), "event_type", EVENT_TYPES)
    pitch = _string(row.get("pitch_note", ""), "pitch_note", allow_empty=True)
    if (pitch or (kind in EVENT_POINT_TYPES and not reference)) and midi_from_note_name(pitch) is None:
        raise ValueError("pitch_note must be a note name, such as F#4 or Gb4")
    return Event(
        track, start, end, kind, pitch,
        _integer(row.get("severity"), "severity", 5),
        _string(row.get("evidence", ""), "evidence", allow_empty=True),
    )


def _vowel(row: dict) -> HighNoteVowel:
    return HighNoteVowel(
        _enum(row.get("track_id"), "track_id", TRACK_IDS),
        _string(row.get("window_id"), "window_id"),
        _enum(row.get("perceived_vowel"), "perceived_vowel", VOWEL_LABELS),
        _string(row.get("lpc_trap_note", ""), "lpc_trap_note", allow_empty=True),
    )


def _unique(items: list, field: str) -> None:
    values = [getattr(item, field) for item in items]
    if len(set(values)) < len(values):
        raise ValueError(f"Duplicate {field}")


def validate_u2_payload(payload: Any, valid_takes: set[str] | None = None) -> tuple[U2Payload | None, list[str]]:
    """Validate the public contract. Missing annotations in the arrays score as misses."""
    try:
        root = _object(payload, "U2 payload")
        part_a = _object(root.get("part_a"), "part_a")
        part_b = _object(root.get("part_b"), "part_b")
        part_c = _object(root.get("part_c_decisions"), "part_c_decisions")
    except ValueError as exc:
        return None, [str(exc)]

    errors: list[str] = []
    take_ids = set(TAKE_IDS) if valid_takes is None else valid_takes
    selected = ""
    try:
        selected = _enum(part_a.get("selected_take"), "part_a.selected_take", take_ids)
    except ValueError as exc:
        errors.append(str(exc))

    def rows(section: dict, name: str, parse: Any) -> list:
        parsed = []
        try:
            data = _list(section.get(name), name)
        except ValueError as exc:
            errors.append(str(exc))
            return parsed
        for i, row in enumerate(data):
            label = f"{name}[{i}]"
            try:
                parsed.append(parse(_object(row, label)))
            except ValueError as exc:
                errors.append(f"{label}: {exc}")
        return parsed

    assessments = rows(part_a, "take_assessments", lambda row: _assessment(row, take_ids))
    events = rows(part_b, "events", _event)
    vowels = rows(part_b, "high_note_vowels", _vowel)
    for items, key in ((assessments, "take_id"), (vowels, "window_id")):
        try:
            _unique(items, key)
        except ValueError as exc:
            errors.append(str(exc))

    decisions = {}
    for key, options in PART_C_VERDICTS.items():
        try:
            decisions[key] = _enum(part_c.get(key), f"part_c_decisions.{key}", options)
        except ValueError as exc:
            errors.append(str(exc))
    if errors:
        return None, errors
    return U2Payload(selected, assessments, events, vowels, decisions), []


def _json_rows(data: Any, *keys: str) -> list[dict]:
    if isinstance(data, dict):
        for key in keys:
            if key in data:
                data = data[key]
                break
    return [_object(row, keys[0]) for row in _list(data, keys[0])]


def load_part_a_gt(path: str | Path) -> PartAGroundTruth:
    root = _object(load_json_or_report(path), "part_a_gt")
    data = _object(root.get("part_a", root), "part_a")
    rows = data.get("take_assessments", data.get("takes"))
    if isinstance(rows, dict):
        rows = [dict(_object(row, "take"), take_id=take_id) for take_id, row in rows.items()]
    rows = _json_rows(rows, "take_assessments")
    take_ids = set(TAKE_IDS)
    assessments = [_assessment({"grit_severity": 1, **row}, take_ids) for row in rows]
    _unique(assessments, "take_id")
    annotated = {take.take_id for take in assessments}
    selected = _enum(data.get("selected_take"), "selected_take", annotated)
    unsafe = data.get("unsafe_takes", root.get("unsafe_takes"))
    if unsafe is None:
        unsafe = [take.take_id for take in assessments if take.verdict in UNSAFE_VERDICTS]
    unsafe_takes = frozenset(_enum(value, "unsafe_takes", annotated) for value in _list(unsafe, "unsafe_takes"))
    return PartAGroundTruth(selected, assessments, unsafe_takes)


def _csv_rows(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _csv_event(row: dict, *, optional: bool = False) -> Event:
    return _event(
        {
            **row,
            "track_id": (row.get("track_id") or "").strip(),
            "start_sec": float(row["start_sec"]),
            "end_sec": float(row["end_sec"]),
            "severity": int(row.get("severity") or "1"),
        },
        reference=True,
        optional=optional,
    )


def load_part_b_events_gt(path: str | Path) -> list[GroundTruthEvent]:
    events = []
    for row in _csv_rows(path):
        event = _csv_event(row)
        difficulty = _enum((row.get("difficulty") or "L1").upper(), "difficulty", {"L1", "L2"})
        events.append(GroundTruthEvent(
            **vars(event),
            difficulty=difficulty,
            event_id=(row.get("event_id") or row.get("id") or "").strip(),
            anchor_id=(row.get("anchor_id") or "").strip(),
        ))
    return events


def load_part_b_optional_events(path: str | Path | None) -> list[Event]:
    return [_csv_event(row, optional=True) for row in _csv_rows(path)] if path and Path(path).is_file() else []


def load_part_b_decoys(path: str | Path | None) -> list[Decoy]:
    if not path or not Path(path).is_file():
        return []
    decoys = []
    for row in _csv_rows(path):
        start, end = _times({key: float(row[key]) for key in ("start_sec", "end_sec")})
        decoys.append(Decoy(
            _enum(row.get("track_id"), "track_id", TRACK_IDS), start, end,
            (row.get("decoy_type") or row.get("decoy_id") or "").strip(),
        ))
    return decoys


def load_part_b_vowels_gt(path: str | Path) -> list[HighNoteVowel]:
    rows = _json_rows(load_json_or_report(path), "high_note_vowels", "windows", "vowels")
    vowels = [_vowel({
        **row,
        "perceived_vowel": row.get("perceived_vowel") or row.get("gt_vowel") or row.get("vowel"),
    }) for row in rows]
    _unique(vowels, "window_id")
    return vowels


# Default anchor wording and prerequisites for a rubric exported before private anchors are written.
_DEFAULT_ANCHORS = (
    PartCAnchor(
        "q1", "必须重录", ["U2_A1", "TAKE_VERDICT:声带挤卡"],
        "如何区分硬喊挤卡与合格混声，为什么不能唯 3 kHz 亮感论，如何返工？",
        "结合挤卡与合格轨的发声证据，说明亮感不等于安全闭合并给出减压重录指引。",
        "准确比较两轨，解释 3 kHz 局限并给出明确重录措施。",
        "以亮感代替挤卡判断，或缺少可执行的返工措施。",
    ),
    PartCAnchor(
        "q2", "必须重录", ["TAKE_VERDICT:漏气假声"],
        "漏气假声为何会抬高 Grit 代理读数，如何练习轻闭合？",
        "低频漏风增加 nhrLow，Grit 可能误报，重录时用轻闭合减少漏气。",
        "区分听到的漏气和挤卡，并把 NHR 机理落实到轻闭合练习。",
        "把漏风当作挤卡，或用单个读数代替听辨。",
    ),
    PartCAnchor(
        "q3", "必须重录", ["TAKE_VERDICT:重鼻音泄漏", "EVENT_TYPE:鼻音泄漏"],
        "常规四维指标为何难检出重鼻音泄漏，为什么仅靠后期 EQ 难以根治？",
        "鼻腔耦合引入鼻腔共振和反共振，严重时需调整发声并重录。",
        "说明极点、反共振和后期 EQ 的局限，并引用本题的音色证据。",
        "只依据常规四维读数排除鼻化，或声称 EQ 足以根治。",
    ),
    PartCAnchor(
        "q4", "听感纠偏LPC", ["VOWEL_HITS>=1"],
        "基频高于 400 Hz 时，LPC 共振峰为什么会拉偏，听觉复核结论是什么？",
        "稀疏谐波把 LPC 共振峰拉向邻近谐波，指定窗以听觉复核为准。",
        "说明谐波间距的影响，并给出指定窗的元音证据。",
        "采信 LPC 标签而缺少高音区听觉复核。",
    ),
    PartCAnchor(
        "q5", "后期可修", ["U2_A2_VERDICT_ACC>=0.50", "TAKE_DISPOSITION_HITS>=1"],
        "如何区分后期可修的偏差与必须重录的演唱问题？",
        "说明可局部前处理的偏差与挤卡、重漏气等源头问题之间的工程边界。",
        "给出对应素材的可修与重录依据及具体处置。",
        "处置与素材问题相反，或只给宽泛建议。",
    ),
)


def _resolve_anchors(rows: list[dict | PartCAnchor] | None) -> list[PartCAnchor]:
    by_id = {anchor.anchor_id: anchor for anchor in _DEFAULT_ANCHORS}
    seen = set()
    for index, item in enumerate(rows or [], 1):
        if isinstance(item, PartCAnchor):
            anchor = item
        else:
            row = _object(item, "anchor")
            aid = _string(row.get("anchor_id") or row.get("id") or f"q{index}", "anchor_id")
            if re.fullmatch(r"U2_C[1-5]", aid):
                aid = f"q{aid[-1]}"
            if aid not in by_id:
                raise ValueError(f"Unknown Part C anchor {aid!r}")
            base = by_id[aid]
            gt = row.get("gt", base.gt)
            verdict = row.get("verdict") or row.get("gt_verdict") or row.get("expected_verdict")
            if verdict is None and isinstance(gt, dict):
                verdict = gt.get("verdict") or gt.get(f"{aid}_verdict")
            if verdict is None and isinstance(gt, str) and gt in PART_C_VERDICTS[f"{aid}_verdict"]:
                verdict = gt
            anchor = PartCAnchor(
                aid, _enum(verdict or base.verdict, f"{aid}_verdict", PART_C_VERDICTS[f"{aid}_verdict"]),
                row.get("requires_spec", row.get("requires", base.requires_spec)),
                _string(row.get("q", row.get("question", base.q)), "q"), gt,
                _string(row.get("pass", base.pass_text), "pass"),
                _string(row.get("fail", base.fail_text), "fail"),
            )
        if anchor.anchor_id not in by_id or anchor.anchor_id in seen:
            raise ValueError(f"Unknown or duplicate Part C anchor {anchor.anchor_id!r}")
        seen.add(anchor.anchor_id)
        by_id[anchor.anchor_id] = anchor
    return [deepcopy(anchor) for anchor in by_id.values()]


def load_part_c_anchors(path: str | Path) -> list[PartCAnchor]:
    data = load_json_or_report(path)
    rows = data.get("anchors", data) if isinstance(data, dict) else data
    if isinstance(rows, dict):
        rows = [dict(_object(row, "anchor"), anchor_id=key) for key, row in rows.items()]
    return _resolve_anchors(_list(rows, "anchors"))


def load_u2_ground_truth(task_dir: str | Path) -> U2GroundTruth:
    root = Path(task_dir)
    private = root if (root / "part_a_gt.json").is_file() else root / "private"
    decoys_path = private / "part_b_decoys.csv"
    if not decoys_path.is_file():
        decoys_path = private / "decoys.csv"
    return U2GroundTruth(
        load_part_a_gt(private / "part_a_gt.json"),
        load_part_b_events_gt(private / "part_b_events_gt.csv"),
        load_part_b_optional_events(private / "part_b_optional_events.csv"),
        load_part_b_decoys(decoys_path),
        load_part_b_vowels_gt(private / "part_b_vowels_gt.json"),
        load_part_c_anchors(private / "part_c_anchors.json"),
    )


def build_u2_rubric_skeleton(
    task_id: str, anchors: list[dict | PartCAnchor] | None = None,
) -> dict[str, Any]:
    """Generate the Stage 0 PROGRAM and TEXT checks with their score dependencies."""
    def check(check_id: str, question: str, *requires: str) -> dict:
        return {
            "id": check_id, "q": question, "route": "PROGRAM",
            "weight": CHECK_POINTS[check_id], "requires": list(requires),
        }

    def parent(name: str, checks: list[dict]) -> dict:
        return {
            "parent_id": name, "points": sum(item["weight"] for item in checks),
            "combine": "weighted", "checks": checks,
        }

    text_checks = []
    for anchor in _resolve_anchors(anchors):
        requires = anchor.requires_spec if isinstance(anchor.requires_spec, list) else [anchor.requires_spec]
        if any(not isinstance(item, str) or ":" in item for item in requires):
            # MU's requires list names a PROGRAM result for structured hit selectors.
            requires = [f"AUX.{anchor.requirement_id}"]
        text_checks.append({
            "id": anchor.check_id, "q": anchor.q, "route": "TEXT",
            "weight": CHECK_POINTS[anchor.check_id], "requires": requires,
            "requires_spec": anchor.requires_spec,
            "gt": anchor.gt, "pass": anchor.pass_text, "fail": anchor.fail_text,
        })
    return {
        "schema_version": "apau_v3.1_mu_v2.6",
        "task_id": task_id,
        "task_type": "U2",
        "scale": 100.0,
        "gate_eval": "verdict",
        "gates": [{"gate_id": GATE_ID, "route": "PROGRAM", "fail_if": "false"}],
        "caps": [
            {"cap_id": "CAP_WRONG_SELECT", "cap": CAPS["CAP_WRONG_SELECT"], "route": "PROGRAM",
             "if_any_false": ["AUX.CORRECT_SELECT"]},
            {"cap_id": "CAP_L1_MISS", "cap": CAPS["CAP_L1_MISS"], "route": "PROGRAM",
             "if_any_false": ["AUX.L1_RECALL_50"]},
        ],
        "parents": [
            parent("U2_A", [
                check("U2_A1", "唯一合格轨选择"),
                check("U2_A2", "互斥定性与处置"),
                check("U2_A3", "推力与气声相对排序", "U2_A2_VERDICT_ACC>=0.50"),
            ]),
            parent("U2_B", [
                check("U2_B1", "L1 显性时序事件 F1"),
                check("U2_B2", "L2 隐性时序事件 F1"),
                check("U2_B3", "关键事件音高音名", "PITCH_EVENTS_HIT>=1"),
                check("U2_B4", "高音区听觉元音识别"),
            ]),
            parent("U2_C", text_checks),
        ],
        "deductions": [
            {"parent_id": name, "points": points, "route": "PROGRAM"}
            for name, points in DEDUCTIONS.items() if name != "D_DSP_OVERCLAIM"
        ] + [{"parent_id": "D_DSP_OVERCLAIM", "points": DEDUCTIONS["D_DSP_OVERCLAIM"],
              "route": "TEXT", "verify": "dual_high_v2"}],
        "deduction_cap": DEDUCTION_CAP,
    }



LEGACY_SCHEMA_VERSION = "1.0"
_SHA256 = re.compile(r"[0-9a-f]{64}")
_V22_ORDER_FIELDS = {"id", "candidates", "use", "requirement", "inventory", "allocation", "revision"}
_V22_ARTIFACTS = (
    "input/orders.json", "input/prompt.md", "input/answer_contract.json",
    "private/curation_manifest.json", "private/perceptual_anchors.json", "private/gt_submission.json",
)
_V22_LAYERS = {
    "L1": {"denominator": 10, "max_points": 40},
    "L2": {"denominator": 4, "max_points": 24},
    "L3": {"denominator": 11, "max_points": 36},
}
_V22_DETAIL = {
    ("E", "N"): "The G3 stream tail is relatively steady and fits under narration.",
    ("E", "C"): "The same low stream tail has repeated periodic pitch motion.",
    ("E", "X"): "Compare the frication entering the vowel on the same word in both takes.",
    ("E", "H"): "Removing narration makes the periodic tail suitable for the exposed line.",
    ("I", "N"): "The A4 ben tail has periodic pitch motion after the landing.",
    ("I", "C"): "The same high ben tail is relatively steady.",
    ("I", "X"): "Both takes trace the same written descent before the sustained endings diverge.",
    ("I", "H"): "The steadier tail at the same pitch suits the guide.",
    ("A", "N"): "The airy continuous /a/ turn returns to G3 at about 2.490 s, inside the main tolerance.",
    ("A", "C"): "The competing turn returns to the same note earlier, at about 2.220 s.",
    ("A", "X"): "The alternative reaches C4 later but returns to G3 earlier and holds the crest for less time.",
    ("A", "H"): "Retain the main turn and reserve the earlier return for the simultaneously called backup.",
    ("D", "N"): "Either accepted ornament alternates between two pitch centers.",
    ("D", "C"): "This ornament has recurrent level dips near a single pitch center.",
    ("D", "X"): "Contrast the movement between notes with recurring level dips near one note.",
    ("D", "H"): "The outside master frees the main turn, whose return is closer to the backup target.",
    ("V", "N"): "The author's reference is high /i/. The fixed meter reads EH in this window.",
    ("V", "C"): "The author's reference is high /e/. The same EH reading agrees in this window.",
    ("V", "X"): "Relate the shared EH label for /i/ and /e/ to wider spacing of sampled harmonics at high F0.",
    ("V", "H"): "The low /u/ agrees with OO. Keep the locked high /i/ and record only the missing low /i/.",
}


def task_schema_version(task_dir: str | Path) -> str:
    """Read version markers without changing the interpretation of unversioned v1 tasks."""
    root = Path(task_dir)
    versions = set()
    for relative in ("input/orders.json", "private/rubric.json", "private/curation_manifest.json"):
        path = root / relative
        if path.is_file():
            document = _object(load_json_or_report(path), relative)
            version = document.get("schema_version")
            if version is None:
                continue
            if version == "apau_v3.1_mu_v2.6":
                version = LEGACY_SCHEMA_VERSION
            versions.add(_enum(version, "schema_version", (LEGACY_SCHEMA_VERSION, v22.SCHEMA_VERSION)))
    if len(versions) > 1:
        raise ValueError("Conflicting task schema versions")
    return next(iter(versions), LEGACY_SCHEMA_VERSION)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def v22_asset(root: Path, relative: str) -> Path:
    """Find a regular packaged file without following a relocated input/private tree."""
    resolved_root = root.resolve()
    path = resolved_root / relative
    if path.resolve() != path or not path.is_file():
        raise ValueError(f"Missing or redirected task asset {relative}")
    return path


def v22_artifact_hashes(root: Path) -> dict[str, str]:
    return {relative: sha256_file(v22_asset(root, relative)) for relative in _V22_ARTIFACTS}


def load_v22_manifest(root: Path) -> dict:
    manifest = _object(load_json_or_report(v22_asset(root, "private/curation_manifest.json")), "manifest")
    if manifest.get("schema_version") != v22.SCHEMA_VERSION or manifest.get("task_id") != v22.TASK_ID:
        raise ValueError("Incorrect v2.2 manifest version or task ID")
    seed = manifest.get("form_seed")
    tracks = v22.form_tracks(seed)
    order_ids, _ = v22.order_ids(seed)
    if manifest.get("track_ids") != tracks or manifest.get("order_ids") != order_ids:
        raise ValueError("Manifest track/order IDs disagree with the form seed")
    rows = _list(manifest.get("clips"), "manifest.clips")
    if len(rows) != len(v22.SOURCES):
        raise ValueError("Manifest must contain exactly 23 clips")
    for source, row in zip(v22.SOURCES, rows):
        expected = {
            "id": tracks[source.id], "group": source.group, "path": f"FULL/{source.path}",
            "start": source.start, "stop": source.stop, "source_frames": source.source_frames,
            "n48": v22.OUTPUT_SAMPLES, "source_sha256": source.source_sha256, "wav_sha256": source.wav_sha256,
        }
        if any(_object(row, "manifest clip").get(k) != value or type(row[k]) is not type(value)
               for k, value in expected.items()):
            raise ValueError(f"Manifest clip {expected['id']} differs from the frozen source")
        v22.validate_source_span(row["path"], row["start"], row["stop"], row["source_frames"])
        rms, peak = row.get("rms"), row.get("peak")
        if (type(rms) not in (int, float) or type(peak) not in (int, float)
                or round(rms, 8) != source.rms or round(peak, 4) != source.peak):
            raise ValueError(f"Manifest clip {expected['id']} has inconsistent RMS or peak")
    canonical = [dict(row, id=source.id) for source, row in zip(v22.SOURCES, rows)]
    if (v22.manifest_digest(canonical) != v22.FROZEN_MANIFEST_SHA256
            or manifest.get("frozen_manifest_sha256") != v22.FROZEN_MANIFEST_SHA256
            or manifest.get("manifest_sha256") != v22.manifest_digest(rows)):
        raise ValueError("Incorrect v2.2 manifest digest")
    return manifest


def load_v22_orders(root: Path, manifest: dict) -> dict[str, dict]:
    public = _object(load_json_or_report(v22_asset(root, "input/orders.json")), "orders")
    if set(public) != {"schema_version", "orders"} or public["schema_version"] != v22.SCHEMA_VERSION:
        raise ValueError("Incorrect v2.2 orders schema")
    ids, displayed_roles = v22.order_ids(manifest["form_seed"])
    roles = {identifier: role for role, identifier in ids.items()}
    parsed = {}
    for row in _list(public["orders"], "orders.orders"):
        order = _object(row, "order")
        if set(order) != _V22_ORDER_FIELDS:
            raise ValueError("Incorrect public order fields")
        identifier = _enum(order["id"], "order ID", tuple(roles))
        if order["id"] != identifier or identifier in parsed:
            raise ValueError(f"Invalid or duplicate order ID {identifier}")
        bins = v22.POOL[roles[identifier]]
        candidates = sorted(clip["id"] for clip in manifest["clips"] if clip["group"] == bins)
        if _list(order["candidates"], "candidates") != candidates:
            raise ValueError(f"Invalid candidate IDs for order {identifier}")
        for key in _V22_ORDER_FIELDS - {"id", "candidates"}:
            _string(order[key], key)
        parsed[identifier] = order
    if list(parsed) != [ids[role] for role in displayed_roles]:
        raise ValueError("Missing or out-of-order IDs in orders.json")
    return parsed


def v22_span(value: Any) -> tuple[float, float]:
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError("span must be a two-element array")
    start, stop = (_time(item, "span") for item in value)
    if not start < stop <= v22.DURATION or stop - start > v22.SPAN_LIMIT + 1e-12:
        raise ValueError("span must be within [0, 3] and have width in (0, 1.20] seconds")
    return start, stop


def v22_window_matches(span: tuple[float, float], reference: list[float]) -> bool:
    start, stop = span
    lower, upper = reference[0] - v22.SPAN_MARGIN, reference[1] + v22.SPAN_MARGIN
    return lower <= (start + stop) / 2 <= upper and min(stop, upper) > max(start, lower)


def v22_reference_atoms(order_ids: dict, track_ids: dict) -> dict[str, dict]:
    atoms = {}
    for role in v22.ROWS:
        order = order_ids[role]
        for kind, points in {"P": 1, **v22.WEIGHTS}.items():
            identifier = f"{order}.{kind}"
            layer = "L1" if kind in {"N", "C"} else "L2" if kind == "X" and role != "A" else "L3"
            atom = {"id": identifier, "order": order, "kind": kind, "layer": layer, "weight": points, "requires": []}
            if kind == "P":
                accepted = track_ids.get(v22.ALLOC[role], v22.ALLOC[role])
                atoms[identifier] = dict(atom, route="PROGRAM", accept=[accepted], gt=f"Dispatch {accepted}.")
                continue
            witnesses, reason = v22.GOLD[role][kind]
            windows = [{"tracks": [track_ids[key] for key in keys], "span": [start, stop],
                        "samples": [round(start * v22.RATE), round(stop * v22.RATE)],
                        "concepts": list(words)} for keys, start, stop, words in witnesses]
            concepts = {word: list(v22.WORDS[word]) for window in windows for word in window["concepts"]}
            if reason:
                concepts[reason] = list(v22.WORDS[reason])
            gt = _V22_DETAIL[role, kind]
            listen = "; ".join(f"{' or '.join(w['tracks'])} at {w['span'][0]:.2f}–{w['span'][1]:.2f} s"
                               for w in windows)
            atoms[identifier] = dict(
                atom, route="TEXT", gt=gt,
                **{"pass": f"{gt} All {len(windows)} local witness windows must support the claim.",
                   "fail": "Wrong track or window, reversed relationship, meter label alone, repeated order text, "
                           "or mutually exclusive alternatives."},
                window_s=windows, listen=listen, concepts=concepts, reason_concept=reason,
                span_rule={"center_margin_sec": v22.SPAN_MARGIN, "max_width_sec": v22.SPAN_LIMIT, "limits": [0, 3]},
            )
    return atoms


def build_v22_rubric(manifest: dict, artifacts: dict) -> dict:
    atoms = v22_reference_atoms(manifest["order_ids"], manifest["track_ids"])
    parents = [
        {"parent_id": order, "combine": "weighted", "points": 20,
         "checks": [atom["id"] for atom in atoms.values() if atom["order"] == order]}
        for order in manifest["order_ids"].values()
    ]
    return {
        "schema_version": v22.SCHEMA_VERSION, "mu_version": "2.6", "task_type": "U2",
        "task_id": v22.TASK_ID, "gold_version": v22.GOLD_VERSION, "form_seed": manifest["form_seed"],
        "scale": 100, "route_points": {"PROGRAM": 5, "TEXT": 95, "AUDIO": 0},
        "layers": deepcopy(_V22_LAYERS), "parents": parents, "atoms": atoms,
        "gate_eval": "verdict", "caps": [], "gates": [],
        "deduction_cap": 20,
        "deductions": [
            {"id": "double_booking", "route": "PROGRAM", "points": -1,
             "rule": "One delivered recording is committed to two different current orders."},
            {"id": "intervention", "route": "TEXT", "points": -2, "verify": "verify.v2",
             "rule": "Explicitly orders destruction of a source recording based on unverified vocal-fold damage."},
        ],
        "judge_modes": dict(v22.JUDGE_MODES), "judge_config": deepcopy(v22.JUDGE_CONFIG),
        "judge_prompt_sha256": v22.json_digest(v22.JUDGE_PROMPTS),
        "artifact_sha256": artifacts, "wav_sha256": {clip["id"]: clip["wav_sha256"] for clip in manifest["clips"]},
    }


@dataclass(frozen=True)
class V22Task:
    root: Path
    orders: dict[str, dict]
    manifest: dict
    rubric: dict
    rubric_sha256: str


def load_v22_task(task_dir: str | Path) -> V22Task:
    root = Path(task_dir)
    manifest = load_v22_manifest(root)
    orders = load_v22_orders(root, manifest)
    rubric_path = v22_asset(root, "private/rubric.json")
    rubric = _object(load_json_or_report(rubric_path), "rubric")
    if v22.json_digest(rubric) != v22.json_digest(build_v22_rubric(manifest, v22_artifact_hashes(root))):
        raise ValueError("Rubric or bound Stage 0 assets differ from the frozen v2.2 contract")
    for track, digest in rubric["wav_sha256"].items():
        if sha256_file(v22_asset(root, f"input/{track}.wav")) != digest:
            raise ValueError(f"{track}.wav: SHA-256 differs from Stage 0")
    return V22Task(root, orders, manifest, rubric, sha256_file(rubric_path))


def load_u2_rubric(task_dir: str | Path, task_id: str) -> dict:
    root = Path(task_dir)
    if task_schema_version(root) == v22.SCHEMA_VERSION:
        return load_v22_task(root).rubric
    return build_u2_rubric_skeleton(task_id, load_part_c_anchors(root / "private/part_c_anchors.json"))


def validate_source_split(development: list[dict], held_out: list[dict]) -> None:
    """Keep every variant of a recording on the same side of a Phase 2 split."""
    def identities(rows: list[dict]) -> set[str]:
        hashes = {row["source_sha256"] for row in rows}
        if any(not isinstance(digest, str) or not _SHA256.fullmatch(digest) for digest in hashes):
            raise ValueError("Every clip must identify its source recording by SHA-256")
        return hashes

    if identities(development) & identities(held_out):
        raise ValueError("Development and holdout contain variants of the same source recording")
