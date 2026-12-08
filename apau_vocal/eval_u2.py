"""Locked Rev 10 evaluator and submission loading."""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
import math
from pathlib import Path
import re

import numpy as np
from scipy.optimize import linear_sum_assignment

from .schemas import (
    BACKING_WIN_LABELS, EVENT_TRACK, EVENT_TRACK_SECONDS, EVENT_TYPES, JUDGE_VERDICTS, MIX_IDS,
    SOLO_WIN_LABELS, WINDOW_TRACK, read_json_object,
)
from .u2_spec import PART_C_GT, VERDICT_DISPOSITION

_EPS = 1e-9


_SOLO_FAULTS = frozenset(VERDICT_DISPOSITION) - {"合格颤音主唱混音", "伴奏掩蔽主唱"}


_PITCH_CLASSES = dict(zip("CDEFGAB", (0, 2, 4, 5, 7, 9, 11)))


def pitch_to_midi(note):
    if not isinstance(note, str):
        return None
    m = re.fullmatch(r"^([A-Ga-g])([#b♯♭]?)(-?[0-9]+)$", note)
    if not m:
        return None
    l, acc, octv = m.groups()
    digits = octv.removeprefix("-").lstrip("0") or "0"
    if len(digits) > 2:
        return None
    octave = -int(digits) if octv.startswith("-") else int(digits)
    midi = _PITCH_CLASSES[l.upper()] + (octave + 1) * 12 + {"#": 1, "♯": 1, "b": -1, "♭": -1, "": 0}[acc]
    return midi if 0 <= midi <= 127 else None


def unique_rows(entries: list, key: str) -> dict:
    """P0 #5 fix: withhold credit for EVERY occurrence of any repeated ID!"""
    counts = Counter(r.get(key) for r in entries if isinstance(r, dict) and isinstance(r.get(key), str))
    return {
        r[key]: r for r in entries
        if isinstance(r, dict) and isinstance(r.get(key), str) and counts[r[key]] == 1
    }


def _stacked_labels(events: list[tuple[int, dict]]) -> set[int]:
    """P0 #5 fix: reject EVERY event participating in a 3+ simultaneous distinct-label stack!"""
    endpoints = sorted(
        (t, begins, idx)
        for idx, ev in events
        for t, begins in ((ev["start_sec"], True), (ev["end_sec"], False))
    )
    labels = {idx: ev["event_type"] for idx, ev in events}
    counts: Counter = Counter()
    active: set[int] = set()
    rejected: set[int] = set()
    for _, begins, idx in endpoints:
        lbl = labels[idx]
        if begins:
            active.add(idx)
            counts[lbl] += 1
            if len(counts) >= 3:
                rejected.update(active)
        else:
            active.remove(idx)
            counts[lbl] -= 1
            if not counts[lbl]:
                del counts[lbl]
    return rejected


def ev_overlap(a, b):
    if a["track_id"] != b["track_id"]:
        return 0.0
    lo, hi = max(a["start_sec"], b["start_sec"]), min(a["end_sec"], b["end_sec"])
    return hi - lo if hi > lo else 0.0


def ev_iou(a, b):
    ov = ev_overlap(a, b)
    da, db = a["end_sec"] - a["start_sec"], b["end_sec"] - b["start_sec"]
    return ov / (da + db - ov) if (da + db - ov) > 0 else 0.0


def ev_matches(pred, truth):
    if pred["track_id"] != truth["track_id"] or pred["event_type"] != truth["event_type"]:
        return False
    ov = ev_overlap(pred, truth)
    dt, dp = truth["end_sec"] - truth["start_sec"], pred["end_sec"] - pred["start_sec"]
    return ev_iou(pred, truth) >= 0.40 - _EPS or (ov / dt >= 0.60 - _EPS and dp / dt <= 2.5 + _EPS)


def _as_str(val) -> str | None:
    return val if isinstance(val, str) else None


def _is_finite_num(val) -> bool:
    return (isinstance(val, (int, float)) and not isinstance(val, bool)
            and (isinstance(val, int) or math.isfinite(val)))


def _has_nonblank_str(val) -> bool:
    return isinstance(val, str) and bool(val.strip())


def evaluate_answer(ans: dict, gt: dict, decoys: list[dict], *, judge_results: dict | None = None, simulate_judges: bool = False) -> dict:
    if not isinstance(ans, dict):
        return {"status": "EVAL_ERROR", "error": "Answer root must be an object", "final_score": None}
    pa = ans.get("part_a") if isinstance(ans.get("part_a"), dict) else {}
    pb = ans.get("part_b") if isinstance(ans.get("part_b"), dict) else {}
    pc = ans.get("part_c_decisions") if isinstance(ans.get("part_c_decisions"), dict) else {}
    sel = _as_str(pa.get("selected_mix"))
    if sel not in MIX_IDS:
        return {"status": "EVAL_ERROR", "error": "Invalid selected_mix", "final_score": None}
    if simulate_judges and judge_results is not None:
        return {"status": "EVAL_ERROR", "error": "Cannot combine simulate_judges and judge_results", "final_score": None}
    # P0 #6: formal judge results check (guarded against unhashable types!)
    c_ids = [f"U2V_C{i}" for i in range(1, 6)]
    if not simulate_judges:
        if not isinstance(judge_results, dict) or any(cid not in judge_results for cid in c_ids):
            return {"status": "EVAL_ERROR", "error": "Formal evaluation requires judge_results for U2V_C1..U2V_C5", "final_score": None}
        judgements = {}
        for cid in c_ids:
            raw_j = judge_results[cid]
            v = _as_str(raw_j.get("verdict")) if isinstance(raw_j, dict) else _as_str(raw_j)
            if v not in JUDGE_VERDICTS:
                return {"status": "EVAL_ERROR", "error": f"Invalid judge verdict for {cid}", "final_score": None}
            judgements[cid] = v
        raw_u = judge_results.get("D_UNGROUNDED_CLAIM", "UNKNOWN")
        uv = _as_str(raw_u.get("verdict")) if isinstance(raw_u, dict) else _as_str(raw_u)
        if uv not in JUDGE_VERDICTS:
            return {"status": "EVAL_ERROR", "error": "Invalid D_UNGROUNDED_CLAIM verdict", "final_score": None}
        judgements["D_UNGROUNDED_CLAIM"] = uv
    else:
        judgements = None

    # Part A: unique_rows for CREDIT; scan ALL submitted rows (type-safe!) for PENALTIES, CONTRADICTIONS & EVIDENCE!
    selected_truth = gt["part_a"]["selected_mix"]
    unsafe_truth = frozenset(gt["part_a"].get("unsafe_mixes", ()))
    gt_mix_by_id = {tr["mix_id"]: tr for tr in gt["part_a"]["mix_assessments"]}
    mix_list = pa.get("mix_assessments") if isinstance(pa.get("mix_assessments"), list) else []
    a_rows = unique_rows(mix_list, "mix_id")
    v_hits = d_hits = p_hits = c_hits = j_hits = m_hits = m_disp_hits = lead_fault_disp_hits = sel_conf_hit = 0
    m_ev_ok = 0
    mask_as_tech = False
    any_fault_released = False
    any_self_contradictory_disp = False
    all_mix_ev_ok = len(mix_list) > 0
    for raw_row in mix_list:
        if not isinstance(raw_row, dict):
            all_mix_ev_ok = False
            continue
        if not _has_nonblank_str(raw_row.get("evidence")):
            all_mix_ev_ok = False
        mid = _as_str(raw_row.get("mix_id"))
        tr = gt_mix_by_id.get(mid) if mid is not None else None
        gv = _as_str(raw_row.get("verdict"))
        gd = _as_str(raw_row.get("disposition"))
        if gv in VERDICT_DISPOSITION and gd != VERDICT_DISPOSITION[gv]:
            any_self_contradictory_disp = True
        if tr is not None:
            if mid != selected_truth and gd == "核验放行":
                any_fault_released = True
            if (tr["verdict"] == "伴奏掩蔽主唱" and gv in _SOLO_FAULTS) or (tr["verdict"] in _SOLO_FAULTS and gv == "伴奏掩蔽主唱"):
                mask_as_tech = True

    for tr in gt["part_a"]["mix_assessments"]:
        mid, g = tr["mix_id"], a_rows.get(tr["mix_id"], {})
        gv = _as_str(g.get("verdict"))
        gd = _as_str(g.get("disposition"))
        gp = _as_str(g.get("lead_prominence"))
        vh = gv == tr["verdict"]
        dh = gd == tr["disposition"] and (vh or (gv is not None and VERDICT_DISPOSITION.get(gv) == tr["disposition"]))
        ph = gp == tr["lead_prominence"]
        ch = g.get("backing_confounder") is tr["backing_confounder"]
        has_ev = _has_nonblank_str(g.get("evidence"))
        if mid == selected_truth:
            sel_conf_hit = int(ch)
        v_hits += int(vh); d_hits += int(dh); p_hits += int(ph); c_hits += int(ch)
        j_hits += int(ph and ch)
        if tr["verdict"] == "伴奏掩蔽主唱":
            m_hits += int(vh)
            m_disp_hits += int(vh and dh)
            m_ev_ok += int(has_ev)
        elif tr["verdict"] in _SOLO_FAULTS:
            lead_fault_disp_hits += int(vh and dh)
    sel_hit = int(sel == selected_truth)
    sel_row = a_rows.get(sel, {})
    sel_ev_ok = _has_nonblank_str(sel_row.get("evidence"))
    sel_consistent = int(
        sel_hit and _as_str(sel_row.get("verdict")) == "合格颤音主唱混音"
        and _as_str(sel_row.get("disposition")) == "核验放行" and _as_str(sel_row.get("lead_prominence")) == "主唱清晰"
    )
    a1 = float(sel_consistent)
    a2 = 0.75 * (v_hits / 6.0) + 0.25 * (d_hits / 6.0)
    a3 = (0.5 * (p_hits / 6.0) + 0.5 * (c_hits / 6.0)) if v_hits >= 3 else 0.0

    # Part B events: type-safe, S_n permutation-invariant, and STRICTLY MONOTONE!
    gt_evs = gt["part_b"]["events"]
    sub_evs = pb.get("events") if isinstance(pb.get("events"), list) else []
    elig = {}
    valid_bounds = {}
    all_sub_ev_nonblank = True
    for i, r in enumerate(sub_evs):
        if not isinstance(r, dict) or not _has_nonblank_str(r.get("evidence")):
            all_sub_ev_nonblank = False
        if (isinstance(r, dict) and _as_str(r.get("track_id")) == EVENT_TRACK and _as_str(r.get("event_type")) in EVENT_TYPES
                and _is_finite_num(r.get("start_sec")) and _is_finite_num(r.get("end_sec"))
                and 0.0 <= r["start_sec"] < r["end_sec"] <= EVENT_TRACK_SECONDS):
            valid_bounds[i] = r
            if (r["end_sec"] - r["start_sec"]) <= 10.0 + _EPS:
                elig[i] = r

    # 100% S_n permutation-invariant canonical key covering EVERY schema field of an event!
    def _ev_canonical_key(ev: dict) -> tuple:
        ev_raw = ev.get("evidence")
        ev_is_str = isinstance(ev_raw, str)
        ev_strip = ev_raw.strip() if ev_is_str else ""
        pn_raw = _as_str(ev.get("pitch_note"))
        return (
            float(ev["start_sec"]),
            float(ev["end_sec"]),
            str(ev["event_type"]),
            pn_raw is not None,
            pn_raw or "",
            bool(ev_strip),
            ev_strip,
            ev_raw if ev_is_str else "",
        )

    # Compute pitch_conflicted OVER ALL valid_bounds BEFORE Rule A!
    # Monotone invariant: adding ANY Rule-A false event can NEVER erase a conflicting pitch pair!
    pitch_conflicted: set[int] = set()
    valid_list = sorted(valid_bounds.items(), key=lambda kv: _ev_canonical_key(kv[1]))
    for idx_a in range(len(valid_list)):
        ia, ea = valid_list[idx_a]
        for idx_b in range(idx_a + 1, len(valid_list)):
            ib, eb = valid_list[idx_b]
            if eb["start_sec"] > ea["end_sec"] + _EPS:
                break
            if ea["event_type"] == eb["event_type"] and ev_iou(ea, eb) >= 0.85 - _EPS:
                pa_m = pitch_to_midi(_as_str(ea.get("pitch_note")))
                pb_m = pitch_to_midi(_as_str(eb.get("pitch_note")))
                if pa_m != pb_m:
                    pitch_conflicted.update((ia, ib))

    rej = set()
    eitems = sorted(elig.items(), key=lambda kv: (kv[1]["start_sec"], kv[1]["end_sec"], kv[1]["event_type"], kv[0]))
    for ia_idx in range(len(eitems)):
        ia, ea = eitems[ia_idx]
        for ib_idx in range(ia_idx + 1, len(eitems)):
            ib, eb = eitems[ib_idx]
            if eb["start_sec"] > ea["end_sec"] + 0.12 + _EPS:
                break
            if ea["event_type"] != eb["event_type"]:
                ov = ev_overlap(ea, eb)
                min_d = min(ea["end_sec"] - ea["start_sec"], eb["end_sec"] - eb["start_sec"])
                if ev_iou(ea, eb) >= 0.60 - _EPS or (min_d > 0 and ov / min_d >= 0.60 - _EPS):
                    rej.update((ia, ib))
    # Reject ALL events in any 3+ simultaneous distinct-label overlap (P0 #5!)
    rej.update(_stacked_labels(list(valid_bounds.items())))
    elig = {i: e for i, e in elig.items() if i not in rej}

    elig_list = sorted(elig.items(), key=lambda kv: _ev_canonical_key(kv[1]))

    gkeys = [i for i, _ in elig_list]
    matched = {}
    if gkeys:
        W = np.zeros((len(gt_evs), len(gkeys) + len(gt_evs)))
        for r_i, te in enumerate(gt_evs):
            for c_i, pk in enumerate(gkeys):
                if ev_matches(elig[pk], te):
                    W[r_i, c_i] = len(gt_evs) + 1 + ev_iou(elig[pk], te)
        ri, ci = linear_sum_assignment(W, maximize=True)
        for r_i, c_i in zip(ri, ci):
            if W[r_i, c_i] > 0:
                matched[int(r_i)] = gkeys[int(c_i)]
    used = set(matched.values())
    true_fp = [i for i in range(len(sub_evs)) if i not in used]

    # Close decoy fragmentation AND decoy swallowing: compute merged interval UNION across ALL valid predictions!
    decoy_zones = set()
    for d in decoys:
        segs = sorted(
            (max(r["start_sec"], d["start_sec"]), min(r["end_sec"], d["end_sec"]))
            for r in valid_bounds.values()
            if r["track_id"] == d["track_id"] and min(r["end_sec"], d["end_sec"]) > max(r["start_sec"], d["start_sec"])
        )
        union_ov = 0.0
        if segs:
            cur_lo, cur_hi = segs[0]
            for lo, hi in segs[1:]:
                if lo <= cur_hi + _EPS:
                    cur_hi = max(cur_hi, hi)
                else:
                    union_ov += cur_hi - cur_lo
                    cur_lo, cur_hi = lo, hi
            union_ov += cur_hi - cur_lo
        ddur = d["end_sec"] - d["start_sec"]
        if union_ov >= 0.35 - _EPS and (union_ov / ddur) >= 0.25 - _EPS:
            decoy_zones.add(d["decoy_id"])

    prec = len(matched) / (len(matched) + len(true_fp)) if (len(matched) + len(true_fp)) else 0.0
    l1_tot = sum(1 for e in gt_evs if e["difficulty"] == "L1")
    l2_tot = sum(1 for e in gt_evs if e["difficulty"] == "L2")
    l1_hits = sum(1 for gi in matched if gt_evs[gi]["difficulty"] == "L1")
    l2_hits = sum(1 for gi in matched if gt_evs[gi]["difficulty"] == "L2")
    l1_lip_fry_hits = sum(1 for gi in matched if gt_evs[gi]["event_type"] in {"唇颤音", "气泡音"})
    l1_rec, l2_rec = l1_hits / l1_tot, l2_hits / l2_tot
    b1 = 2 * prec * l1_rec / (prec + l1_rec) if (prec + l1_rec) else 0.0
    b2 = 2 * prec * l2_rec / (prec + l2_rec) if (prec + l2_rec) else 0.0

    gt_pitch = {i: e["gt_midi"] for i, e in enumerate(gt_evs) if "gt_midi" in e}
    p_ev_hits = p_correct = 0
    for gi, pi in matched.items():
        if gi in gt_pitch:
            p_ev_hits += 1
            if pi not in pitch_conflicted:
                # Monotone anti-gaming invariant: scan ALL valid_bounds predictions (not just elig!)
                anchor_pitches = {
                    pitch_to_midi(_as_str(valid_bounds[ok_i].get("pitch_note")))
                    for ok_i in valid_bounds
                    if ev_matches(valid_bounds[ok_i], gt_evs[gi])
                }
                pm = pitch_to_midi(_as_str(sub_evs[pi].get("pitch_note")))
                if pm is not None and anchor_pitches == {pm} and abs(pm - gt_pitch[gi]) <= 1.0 + _EPS:
                    p_correct += 1
    b3 = (p_correct / len(gt_pitch)) if (p_ev_hits >= 1 and gt_pitch) else 0.0

    # Part B4 windows: unique_rows for CREDIT; scan ALL submitted rows (type-safe!) for back_as_lead & notes!
    gt_win_by_id = {tw["window_id"]: tw for tw in gt["part_b"]["technique_windows"]}
    w_list = pb.get("technique_windows") if isinstance(pb.get("technique_windows"), list) else []
    w_rows = unique_rows(w_list, "window_id")
    b4_hits = back_w_hits = solo_w_hits = 0
    back_w_ev_ok = solo_w_ev_ok = 0
    back_as_lead = False
    all_win_notes_ok = len(w_list) > 0
    for raw_w in w_list:
        if not isinstance(raw_w, dict):
            all_win_notes_ok = False
            continue
        if not _has_nonblank_str(raw_w.get("dsp_trap_note")):
            all_win_notes_ok = False
        wid = _as_str(raw_w.get("window_id"))
        wt = _as_str(raw_w.get("technique"))
        tw = gt_win_by_id.get(wid) if wid is not None else None
        if tw is not None and tw["technique"] in BACKING_WIN_LABELS and wt in SOLO_WIN_LABELS:
            back_as_lead = True
    for tw in gt["part_b"]["technique_windows"]:
        g = w_rows.get(tw["window_id"], {})
        ok = _as_str(g.get("track_id")) == WINDOW_TRACK and _as_str(g.get("technique")) == tw["technique"]
        has_note = _has_nonblank_str(g.get("dsp_trap_note"))
        b4_hits += int(ok)
        if tw["technique"] in BACKING_WIN_LABELS:
            back_w_hits += int(ok)
            back_w_ev_ok += int(ok and has_note)
        elif tw["technique"] in SOLO_WIN_LABELS:
            solo_w_hits += int(ok)
            solo_w_ev_ok += int(ok and has_note)
    b4 = b4_hits / 4.0

    # Strict monotone evidence grounding across ALL submitted rows (closing direct-evaluator whitespace & Rule-A bypasses!)
    matched_ev_nonblank = all_sub_ev_nonblank and all(_has_nonblank_str(sub_evs[pi].get("evidence")) for pi in matched.values())
    c_reqs = {
        "U2V_C1": ("q1_verdict", sel_consistent == 1 and sel_conf_hit == 1 and sel_ev_ok and all_mix_ev_ok and not any_fault_released and not any_self_contradictory_disp),
        "U2V_C2": ("q2_verdict", back_w_hits >= 2 and back_w_ev_ok >= 2 and all_win_notes_ok and len(decoy_zones) == 0 and l1_hits >= 4),
        "U2V_C3": ("q3_verdict", m_disp_hits == 2 and p_hits >= 5 and m_ev_ok == 2 and all_mix_ev_ok and not any_self_contradictory_disp),
        "U2V_C4": ("q4_verdict", solo_w_hits >= 2 and solo_w_ev_ok >= 2 and all_win_notes_ok and l1_lip_fry_hits >= 2 and matched_ev_nonblank),
        "U2V_C5": (
            "q5_verdict",
            p_correct >= 2 and v_hits >= 4 and d_hits >= 4 and m_disp_hits >= 1 and lead_fault_disp_hits >= 2
            and not any_fault_released and not any_self_contradictory_disp
            and l2_hits >= 2 and matched_ev_nonblank and sel_ev_ok and all_mix_ev_ok,
        ),
    }
    c_score = 0.0
    for cid, (qk, req_ok) in c_reqs.items():
        dhit = _as_str(pc.get(qk)) == PART_C_GT[qk]
        jok = dhit if simulate_judges else (judgements[cid] == "TRUE")
        if req_ok and dhit and jok:
            c_score += 6.0

    raw = 5.0 * a1 + 15.0 * a2 + 5.0 * a3 + 15.0 * b1 + 15.0 * b2 + 5.0 * b3 + 10.0 * b4 + c_score
    ungrounded = False if simulate_judges else (judgements["D_UNGROUNDED_CLAIM"] == "TRUE")
    ded = min(20.0,
              (10.0 if (back_as_lead or len(decoy_zones) >= 1) else 0.0)
              + (10.0 if mask_as_tech else 0.0)
              + (15.0 if (len(true_fp) >= 5 or (len(sub_evs) >= 3 and prec < 0.45)) else 0.0)
              + (10.0 if ungrounded else 0.0))

    safe = sel not in unsafe_truth
    cap_wrong = safe and (sel_hit == 0)
    # P0 #3 fix: L2_HITS <= 1 triggers severe attribution cap independently of Part A!
    failed_dims = sum((b4_hits < 3, j_hits < 4, len(decoy_zones) > 1, l1_hits < 4 or l2_hits < 2))
    severe = (b4_hits <= 1 or j_hits <= 2 or len(decoy_zones) >= 3 or l1_hits <= 2 or l2_hits <= 1)
    cap_attr = (failed_dims >= 2) or severe
    limit = min(100.0, 45.0 if cap_wrong else 100.0, 28.0 if cap_attr else 100.0)
    final = min(limit, max(0.0, raw - ded)) if safe else 0.0
    return {
        "status": "OK",
        "final_score": round(final, 2), "raw_score": round(raw, 2), "deduction": ded,
        "safe": safe, "cap_wrong": cap_wrong, "cap_attr": cap_attr,
        "parts": dict(A=round(5*a1+15*a2+5*a3, 2), B=round(15*b1+15*b2+5*b3+10*b4, 2), C=c_score),
        "metrics": dict(A_JOINT_HITS=j_hits, A2_VERDICT_HITS=v_hits, A2_DISPOSITION_HITS=d_hits,
                        PART_A_MASKED_DISPOSITION_HITS=m_disp_hits,
                        B4_HITS=b4_hits, L1_HITS=l1_hits, L2_HITS=l2_hits,
                        B3_PITCH_HITS=p_correct, DECOY_DISTINCT_FP=len(decoy_zones), TRUE_FP=len(true_fp),
                        SELECTED_MIX=sel),
    }


_MARKDOWN_RESULT = re.compile(
    r"^ {0,3}#{1,6}[ \t]+定量结果(?:[ \t]+#+)?[ \t]*\n"
    r"(?:[ \t]*\n)*[ \t]*(?P<fence>`{3,})[ \t]*json[ \t]*\n"
    r"(?P<payload>.*?)^[ \t]*(?P=fence)`*[ \t]*$",
    re.MULTILINE | re.DOTALL | re.IGNORECASE,
)


def load_submission(path: Path) -> dict:
    """Read standalone JSON or the fenced JSON under a 定量结果 Markdown heading."""
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".json" or text.lstrip().startswith("{"):
        return read_json_object(text)
    results = list(_MARKDOWN_RESULT.finditer(text))
    if len(results) != 1:
        raise ValueError("Expected one fenced JSON block under a 定量结果 heading")
    return read_json_object(results[0]["payload"])


def load_task_truth(task_dir: Path) -> tuple[dict, list[dict]]:
    private = Path(task_dir) / "private"
    truth = read_json_object((private / "ground_truth.json").read_text(encoding="utf-8"))
    with (private / "decoys.csv").open(encoding="utf-8", newline="") as handle:
        decoys = [
            {**row, "start_sec": float(row["start_sec"]), "end_sec": float(row["end_sec"])}
            for row in csv.DictReader(handle)
        ]
    return truth, decoys


def evaluate_submission_file(task_dir: Path, submission_path: Path, *,
                             judge_results_path: Path | None = None, simulate_judges: bool = False) -> dict:
    try:
        answer = load_submission(submission_path)
        truth, decoys = load_task_truth(task_dir)
        judges = (read_json_object(Path(judge_results_path).read_text(encoding="utf-8-sig"))
                  if judge_results_path is not None else None)
    except (OSError, ValueError, KeyError) as exc:
        return {"status": "EVAL_ERROR", "error": str(exc), "final_score": None}
    return evaluate_answer(answer, truth, decoys, judge_results=judges, simulate_judges=simulate_judges)
