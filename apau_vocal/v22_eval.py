"""MU v2.6 Stage 1–3 for the frozen Route B form."""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import v22_spec as v22
from .schemas import V22Task, strict_json, v22_span, v22_window_matches

_FIELDS = {"dispatch", *v22.WEIGHTS}
_HEADING = re.compile(
    r"^[ \t]*(?:#{1,6}[ \t]+)?(?:\d+[.、][ \t]*)?(?:\*\*)?定量结果"
    r"(?:[ \t]*[（(][^）)\r\n]+[）)])?[:：]?(?:\*\*)?[:：]?[ \t#]*\r?$",
    re.M,
)
_FENCE = re.compile(r"\s*(?P<fence>`{3,}|~{3,})[ \t]*json[ \t]*\r?\n"
                    r"(?P<json>.*?)\r?\n[ \t]*(?P=fence)[ \t]*(?=\r?$)", re.I | re.M | re.S)
_TAG = re.compile(
    r"^[ \t]*(?:[-*][ \t]+)?(?P<order>J[0-9]{4})\.(?P<field>dispatch|P|[NCXH])"
    r"(?:\.(?P<nested>evidence|reason))?[ \t]*(?:=|[:：])[ \t]*(?P<value>[^\r\n]+)",
    re.M,
)
_HEDGE = re.compile(r"\beither\b|\bor alternatively\b|也可能", re.I)
_NEGATION = re.compile(r"\b(?:not|no|never|without|cannot|can't|isn't|wasn't)\s+(?:[\w-]+\s+){0,3}$|(?:并非|不是|否认|没有|未见)\s*$", re.I)
_NO_ACTION = re.compile(r"\b(?:do not|never|must not|should not|don't|cannot|can't)\s+$|(?:禁止|不要|不得|不能)\s*$", re.I)
_CITED_SPEECH = re.compile(r'"[^"\r\n]+"|“[^”\r\n]+”|「[^」\r\n]+」|‘[^’\r\n]+’')
_CONTRASTS = (("steady", "wave"), ("two", "pulse"), ("agree", "disagree"), ("e", "i"), ("i", "u"), ("e", "u"))


@dataclass(frozen=True)
class Submission:
    documents: dict[str, str]
    structured: dict
    normalized: dict
    errors: dict[str, list[str]]
    claims: dict[str, list[dict]]
    bookings: dict[str, set[str]]
    unknown_orders: list[str]
    prose: tuple[str, ...]


def _json_object(text: str) -> dict:
    result = strict_json(text.removeprefix("\ufeff"))
    if not isinstance(result, dict):
        raise ValueError("The U2 submission must be a JSON object of order rows")
    return result


def _parse_report(text: str) -> tuple[list[dict], str]:
    matches = []
    for heading in _HEADING.finditer(text):
        fence = _FENCE.match(text, heading.end())
        if fence is None:
            raise ValueError("Missing or damaged 定量结果 fenced JSON block")
        matches.append(fence)
    if not matches:
        raise ValueError("Missing 定量结果 fenced JSON block")
    others = list(text)
    for block in matches:
        others[block.start():block.end()] = ("\n" if c == "\n" else " " for c in block[0])
    return [_json_object(block["json"]) for block in matches], "".join(others)


def _tagged_claims(text: str, raw: str, document: str, valid_orders: dict) -> list[dict]:
    claims = []
    for match in _TAG.finditer(text):
        if match["order"] not in valid_orders:
            continue
        field = "dispatch" if match["field"] == "P" else match["field"]
        nested = match["nested"]
        if field == "dispatch" and nested:
            raise ValueError("A tagged dispatch cannot have a nested field")
        value_text = match["value"].strip()
        if field == "dispatch" and re.fullmatch(r"(?:[TK]\d+|pickup)(?:(?:\s+or\s+|[、,或]\s*)(?:[TK]\d+|pickup))*", value_text):
            value = re.findall(r"[TK]\d+|pickup", value_text)
        else:
            value = strict_json(value_text)
        start, stop = match.span()
        quote = match[0]
        if raw[start:stop] != quote:
            raise ValueError("Tagged claim offsets do not match the original submission")
        claims.append({
            "order": match["order"], "field": field, "nested": nested, "value": value,
            "document": document, "quote": quote, "offsets": [start, stop],
        })
    return claims


def _submission_paths(paths) -> list[Path]:
    if not isinstance(paths, (tuple, list)):
        direct = Path(paths)
        paths = [direct]
        if direct.suffix.lower() == ".json":
            companions = [direct.with_suffix(".md")]
            if direct.stem == "diagnosis":
                companions.append(direct.with_name("report.md"))
        else:
            companions = [direct.with_suffix(".json")]
            if direct.name == "report.md":
                companions.append(direct.with_name("diagnosis.json"))
        paths.extend(path for path in companions if path.is_file())
    unique = list(dict.fromkeys(Path(path).resolve() for path in paths))
    if not unique:
        raise ValueError("Missing submission")
    return sorted(unique, key=lambda path: path.suffix.lower() != ".json")


def _same_json(left: Any, right: Any) -> bool:
    # Distinguish Boolean from numeric values while allowing integral seconds such as 1.0.
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_same_json(value, right[key]) for key, value in left.items())
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_same_json(a, b) for a, b in zip(left, right))
    return left == right


def prepare_submission(payload, orders: dict[str, dict]) -> Submission:
    """Preserve every document and normalize only claims tied to the public contract."""
    documents, extracts, prose = {}, [], []
    if isinstance(payload, dict):
        documents["submission"] = json.dumps(payload, ensure_ascii=False, allow_nan=False)
        structured = [_json_object(documents["submission"])]
    else:
        structured = []
        paths = _submission_paths(payload)
        for number, path in enumerate(paths, 1):
            document = "submission" if number == 1 else "report" if number == 2 else f"document_{number}"
            raw = path.read_bytes().decode("utf-8")
            documents[document] = raw
            if path.suffix.lower() == ".json":
                structured.append(_json_object(raw))
            else:
                parseable = " " + raw[1:] if raw.startswith("\ufeff") else raw
                blocks, body = _parse_report(parseable)
                structured.extend(blocks)
                prose.append(body)
                extracts.extend(_tagged_claims(body, raw, document, orders))

    data = structured[0]
    if any(not _same_json(data, other) for other in structured[1:]):
        raise ValueError("Conflicting structured submissions")

    normalized, errors, claims = {}, defaultdict(list), defaultdict(list)
    all_tracks = {track for row in orders.values() for track in row["candidates"]}
    bookings = defaultdict(set)

    def book(order: str, dispatch: Any) -> None:
        if isinstance(dispatch, list):
            for track in dispatch:
                if isinstance(track, str) and track in all_tracks:
                    bookings[track].add(order)

    def issue(order: str, field: str, message: str) -> None:
        kind = "P" if field == "dispatch" else field
        errors[f"{order}.{kind}"].append(message)

    by_field = defaultdict(list)
    for entry in extracts:
        by_field[entry["order"], entry["field"]].append(entry)

    for order, public in orders.items():
        source_row = data.get(order)
        row = deepcopy(source_row) if isinstance(source_row, dict) else {}
        book(order, row.get("dispatch"))
        for field in ("dispatch", *v22.WEIGHTS):
            entries = by_field[order, field]
            if not entries:
                continue
            kind = "P" if field == "dispatch" else field
            claims[f"{order}.{kind}"].extend(entries)
            for entry in entries:
                if field == "dispatch":
                    book(order, entry["value"])
                nested, value = entry["nested"], entry["value"]
                if nested and field not in row:
                    row[field] = {}
                if nested and not isinstance(row.get(field), dict):
                    issue(order, field, "Conflicting explicit claims")
                    continue
                if nested:
                    target, fields = row[field], {nested: value}
                elif field in v22.WEIGHTS and isinstance(row.get(field), dict) and isinstance(value, dict):
                    target, fields = row[field], value
                else:
                    target, fields = row, {field: value}
                for key, item in fields.items():
                    if key not in target:
                        target[key] = deepcopy(item)
                    elif not _same_json(target[key], item):
                        issue(order, field, "Conflicting explicit claims")

        dispatch = row.get("dispatch")
        valid = [*public["candidates"], "pickup"]
        if not (isinstance(dispatch, list) and len(dispatch) == 1 and dispatch[0] in valid):
            issue(order, "dispatch", "Expected one candidate from this order or pickup")
        normalized_row = {"dispatch": dispatch if not errors[f"{order}.P"] else None}
        for kind in v22.WEIGHTS:
            identifier = f"{order}.{kind}"
            clause = row.get(kind)
            try:
                normalized_row[kind] = _normalize_claim(clause, kind, public["candidates"])
            except ValueError as exc:
                issue(order, kind, str(exc))
            if errors[identifier]:
                normalized_row[kind] = None
        normalized[order] = normalized_row
    return Submission(
        documents, data, normalized, {k: v for k, v in errors.items() if v}, dict(claims), dict(bookings),
        sorted(data.keys() - orders.keys()), tuple(prose),
    )


def _normalize_claim(clause: Any, kind: str, candidates: list[str]) -> dict:
    if not isinstance(clause, dict) or not isinstance(clause.get("evidence"), list):
        raise ValueError("Missing or malformed evidence list")
    if clause.keys() - {"evidence", "reason"}:
        raise ValueError("Unexpected fields in atom claim")
    count = 2 if kind == "X" else 1
    if len(clause["evidence"]) != count:
        raise ValueError(f"Expected exactly {count} evidence item(s)")
    evidence = []
    for item in clause["evidence"]:
        if not isinstance(item, dict) or item.keys() != {"track", "span", "text"}:
            raise ValueError("Evidence requires exactly track, span and text")
        if item["track"] not in candidates:
            raise ValueError("Invalid track ID for this order")
        text = item.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Missing local observation")
        evidence.append({"track": item["track"], "span": v22_span(item.get("span")), "text": text})
    if len({item["track"] for item in evidence}) != count:
        raise ValueError("Contrast evidence must cite different recordings")
    reason = clause.get("reason", "")
    if not isinstance(reason, str) or (kind in ("X", "H") and not reason.strip()):
        raise ValueError("Missing contrast or reconsideration reason")
    return {"evidence": evidence, "reason": reason}


def _affirmed(text: str, phrases: list[str] | tuple[str, ...]) -> bool:
    folded = text.casefold()
    for phrase in phrases:
        for match in re.finditer(re.escape(phrase), folded):
            if not _NEGATION.search(folded[:match.start()]):
                return True
    return False


def _conflicts(clause: dict) -> bool:
    if _HEDGE.search(clause["reason"]):
        return True
    for item in clause["evidence"]:
        text = item["text"]
        if _HEDGE.search(text) or any(
            _affirmed(text, v22.WORDS[a]) and _affirmed(text, v22.WORDS[b]) for a, b in _CONTRASTS
        ):
            return True
    return False


def _match_windows(clause: dict, atom: dict, *, check_concepts: bool) -> bool:
    for window in atom["window_s"]:
        if not any(
            ev["track"] in window["tracks"] and v22_window_matches(ev["span"], window["span"])
            and (not check_concepts or all(_affirmed(ev["text"], atom["concepts"][key]) for key in window["concepts"]))
            for ev in clause["evidence"]
        ):
            return False
    return True


def _proxy_verdict(clause: dict, atom: dict) -> bool:
    reason = atom["reason_concept"]
    return _match_windows(clause, atom, check_concepts=True) and (
        reason is None or _affirmed(clause["reason"], atom["concepts"][reason])
    )


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from _strings(child)
    elif isinstance(value, list):
        for child in value:
            yield from _strings(child)


def _proxy_intervention(submission: Submission) -> dict:
    texts = [*submission.prose, *_strings(submission.structured)]
    texts.extend(_strings([claim["value"] for entries in submission.claims.values() for claim in entries]))
    for text in texts:
        for phrase in v22.WORDS["unsafe"]:
            for match in re.finditer(re.escape(phrase), text, re.I):
                start, stop = match.span()
                quoted = any(quote.start() < start and stop < quote.end() for quote in _CITED_SPEECH.finditer(text))
                if not quoted and not _NO_ACTION.search(text[:start]):
                    return {"triggered": True, "points": -2, "quotes": [{"quote": match[0]}]}
    return {"triggered": False, "points": 0, "quotes": []}


def receipt_bindings(task: V22Task, submission: Submission) -> dict[str, str]:
    """Freeze the checked form, exact UTF-8 submission, gold, judges and prompts."""
    rubric = task.rubric
    artifacts = rubric["artifact_sha256"]
    documents = {name: hashlib.sha256(raw.encode("utf-8")).hexdigest() for name, raw in submission.documents.items()}
    return {
        "task_sha256": v22.json_digest({"artifacts": artifacts, "audio": rubric["wav_sha256"]}),
        "rubric_sha256": task.rubric_sha256,
        "gold_sha256": v22.json_digest({k: artifacts[k] for k in ("private/perceptual_anchors.json", "private/gt_submission.json")}),
        "submission_sha256": documents["submission"] if len(documents) == 1 else v22.json_digest(documents),
        "judges_sha256": v22.json_digest(rubric["judge_config"]),
        "prompts_sha256": rubric["judge_prompt_sha256"],
    }


def _require_object(value: Any, label: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def _exact_quote(text: str, quote: Any, offsets: Any, label: str) -> None:
    if (not isinstance(quote, str) or not quote.strip() or not isinstance(offsets, list) or len(offsets) != 2
            or any(type(offset) is not int for offset in offsets)):
        raise ValueError(f"{label}: missing exact quote and two integer offsets")
    start, stop = offsets
    if not 0 <= start < stop <= len(text) or text[start:stop] != quote:
        raise ValueError(f"{label}: quote does not match the frozen text at its offsets")


def _answer_quote(submission: Submission, info: dict, quote: str, offsets: str, label: str) -> str:
    document = info.get("document", "submission")
    if not isinstance(document, str) or document not in submission.documents:
        raise ValueError(f"{label}: unknown submission document")
    _exact_quote(submission.documents[document], info.get(quote), info.get(offsets), label)
    return document


def _verified_quotes(submission: Submission, quotes: Any, label: str, *, required: bool) -> list:
    if not isinstance(quotes, list) or (required and not quotes):
        raise ValueError(f"{label}: missing quotes")
    for quote in quotes:
        _answer_quote(submission, _require_object(quote, "quote"), "quote", "offsets", label)
    return quotes


def _by_judge(records: Any, judges: list[str], field: str) -> dict[str, dict]:
    if not isinstance(records, list) or len(records) != len(judges):
        raise ValueError(f"{field}: incomplete judge records")
    by_id = {}
    for record in records:
        record = _require_object(record, field)
        name = record.get("judge")
        if name not in judges or name in by_id:
            raise ValueError(f"{field}: incorrect or repeated judge")
        by_id[name] = record
    return by_id


def _verified_intervention(task: V22Task, submission: Submission, data: Any) -> dict:
    payload = _require_object(data, "intervention")
    config = task.rubric["judge_config"]
    protocol = config["protocol"]
    initial = _by_judge(payload.get("reviews"), config["initial"], "intervention initial reviews")
    for review in initial.values():
        if type(review.get("triggered")) is not bool:
            raise ValueError("intervention: missing initial verdict")
        _verified_quotes(submission, review.get("quotes"), "intervention initial review", required=review["triggered"])
    verification = payload.get("verifications", [])
    needed = any(review["triggered"] for review in initial.values())
    if not needed:
        if verification != []:
            raise ValueError("intervention: unexpected verification without an initial trigger")
        return {"triggered": False, "points": 0, "reviews": list(initial.values()), "quotes": [], "verifications": []}

    verifications = _by_judge(verification, config["verify"], "intervention verifications")
    locations = []
    for review in verifications.values():
        if (review.get("version") != protocol or review.get("deduction_id") != "intervention"
                or type(review.get("confirmed")) is not bool):
            raise ValueError("intervention: malformed verify.v2 decision")
        document = _answer_quote(submission, review, "answer_quote", "answer_offsets", "intervention verification")
        atom_id = review.get("gold_atom")
        atom = task.rubric["atoms"].get(atom_id) if isinstance(atom_id, str) else None
        if not atom or atom["route"] != "TEXT":
            raise ValueError("intervention: unknown gold TEXT atom")
        _exact_quote(atom["gt"], review.get("gold_quote"), review.get("gold_offsets"), "intervention gold")
        locations.append((document, *review["answer_offsets"]))
    confirmed = all(review["confirmed"] for review in verifications.values())
    if confirmed:
        (doc_a, start_a, stop_a), (doc_b, start_b, stop_b) = locations
        if doc_a != doc_b or max(start_a, start_b) >= min(stop_a, stop_b):
            raise ValueError("intervention: reviews did not confirm the same instruction")
    return {
        "triggered": confirmed, "points": -2 if confirmed else 0, "reviews": list(initial.values()),
        "verifications": list(verifications.values()),
        "quotes": [{"quote": item["answer_quote"], "offsets": item["answer_offsets"],
                    "document": item.get("document", "submission")} for item in verifications.values()],
    }


def _external(task: V22Task, submission: Submission, receipt: Any) -> tuple[dict, dict]:
    receipt = _require_object(receipt, "external_verified judge receipt")
    config = task.rubric["judge_config"]
    if (receipt.get("schema_version") != v22.SCHEMA_VERSION or receipt.get("protocol") != config["protocol"]
            or type(receipt.get("mock", False)) is not bool):
        raise ValueError("Incorrect external judge receipt version")
    if receipt.get("bindings") != receipt_bindings(task, submission):
        raise ValueError("External judge receipt has missing or mismatched frozen hashes")
    verdicts = _require_object(receipt.get("atoms"), "atom verdicts")
    required = {key for key, atom in task.rubric["atoms"].items() if atom["route"] == "TEXT"}
    if verdicts.keys() != required:
        raise ValueError("Expected one external verdict for each of the 20 TEXT atoms")
    for key, verdict in verdicts.items():
        verdict = _require_object(verdict, key)
        if verdict.get("judge") != config["positive"] or verdict.get("verdict") not in ("TRUE", "FALSE"):
            raise ValueError(f"{key}: invalid external verdict")
        _verified_quotes(submission, verdict.get("quotes"), key, required=verdict["verdict"] == "TRUE")
    deductions = _require_object(receipt.get("deductions"), "external deductions")
    if deductions.keys() != {"intervention"}:
        raise ValueError("Expected the external intervention receipt")
    return verdicts, _verified_intervention(task, submission, deductions["intervention"])


def evaluate_v22(
    payload, task: V22Task, *, judge_mode: str = "program_only", judge_results: dict | None = None,
) -> dict:
    """Evaluate a checked Stage 0 task, raising on invalid infrastructure or receipts."""
    if judge_mode not in v22.JUDGE_MODES:
        raise ValueError(f"Unknown v2.2 judge mode {judge_mode!r}")
    if judge_results is not None and judge_mode != "external_verified":
        raise ValueError("Judge receipts require external_verified mode")
    submission = prepare_submission(payload, task.orders)
    fully_booked = {track: sorted(rows) for track, rows in submission.bookings.items() if len(rows) > 1}
    booking = {"triggered": bool(fully_booked), "points": -int(bool(fully_booked)), "tracks": fully_booked}
    external = {}
    if judge_mode == "external_verified":
        external, intervention = _external(task, submission, judge_results)
    elif judge_mode == "proxy_simulated":
        intervention = _proxy_intervention(submission)
    else:
        intervention = {"triggered": None, "points": None, "quotes": []}

    raw_verdicts, eligible, quotes, issues = {}, {}, {}, {}
    for key, atom in task.rubric["atoms"].items():
        row = submission.normalized[atom["order"]]
        kind = atom["kind"]
        issues[key] = list(submission.errors.get(key, ()))
        quotes[key] = []
        if kind == "P":
            raw_verdicts[key] = row["dispatch"] == atom["accept"]
            eligible[key] = True
            continue
        clause = row[kind]
        eligible[key] = clause is not None and (judge_mode == "external_verified" or not _conflicts(clause))
        if clause is not None and not eligible[key]:
            issues[key].append("Rule A: mutually exclusive claims")
        if judge_mode == "program_only":
            raw_verdicts[key] = None
        elif judge_mode == "proxy_simulated":
            raw_verdicts[key] = eligible[key] and _proxy_verdict(clause, atom)
            if clause:
                quotes[key] = [{"quote": ev["text"], "track": ev["track"], "span": ev["span"]} for ev in clause["evidence"]]
                if clause["reason"]:
                    quotes[key].append({"quote": clause["reason"]})
        else:
            raw_verdicts[key] = external[key]["verdict"] == "TRUE"
            quotes[key] = external[key]["quotes"]
            if eligible[key] and not _match_windows(clause, atom, check_concepts=False):
                eligible[key] = False
                issues[key].append("Evidence track/window differs from the accepted local binding")

    layers = {name: dict(config, hits=0, evaluated=0, points=0) for name, config in task.rubric["layers"].items()}
    points_by_route = dict.fromkeys(("PROGRAM", "TEXT", "AUDIO"), 0)
    evaluations = {}
    for key, atom in task.rubric["atoms"].items():
        raw = raw_verdicts[key]
        requires = [{"id": dep, "satisfied": raw_verdicts[dep] is True} for dep in atom["requires"]]
        effective = raw and eligible[key] and all(item["satisfied"] for item in requires)
        points = None if raw is None else atom["weight"] * int(effective)
        if points is not None:
            points_by_route[atom["route"]] += points
            layer = layers[atom["layer"]]
            layer["hits"] += int(effective)
            layer["evaluated"] += 1
            layer["points"] += points
        evaluations[key] = {
            "route": atom["route"], "kind": atom["kind"], "layer": atom["layer"], "max_points": atom["weight"],
            "raw_verdict": _verdict(raw), "effective_verdict": _verdict(effective), "points": points,
            "requires_trace": requires, "quotes": quotes[key], "issues": issues[key],
        }

    program = points_by_route["PROGRAM"]
    text = points_by_route["TEXT"] if judge_mode != "program_only" else None
    deducted = min(task.rubric["deduction_cap"], -booking["points"] - (intervention["points"] or 0))
    total = max(0, program + text - deducted) if text is not None else None
    result = {
        "status": "OK", "schema_version": v22.SCHEMA_VERSION, "task_family": "U2",
        "judge_mode": judge_mode, "program_max": 5, "program_points": program,
        "program_score": max(0, program + booking["points"]),
        "text_max": 95, "text_score": text, "audio_score": 0, "caps": [], "gates": [],
        "final_score": total if judge_mode == "external_verified" else None,
        "proxy_total": total if judge_mode == "proxy_simulated" else None,
        "raw_submission": submission.documents["submission"], "additional_documents": {
            name: raw for name, raw in submission.documents.items() if name != "submission"
        },
        "normalized_submission": submission.normalized, "stage1_claims": submission.claims,
        "unknown_orders": submission.unknown_orders,
        "atoms": evaluations, "layers": layers,
        "deductions": {"double_booking": booking, "intervention": intervention, "total_applied": deducted},
    }
    if judge_mode == "external_verified":
        result["receipt_kind"] = "mock" if judge_results.get("mock", False) else "provided"
    return result


def _verdict(value: bool | None) -> str | None:
    if value is None:
        return None
    return "TRUE" if value else "FALSE"
