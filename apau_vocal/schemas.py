"""U2 submission and ground-truth formats, with the MU v2.6 rubric export."""

from __future__ import annotations

import csv
import json
import math
import re
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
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
    return json.loads(raw, parse_constant=_reject_constant, parse_float=_json_float, object_pairs_hook=_json_object)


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
