# APAU U2 vocal diagnosis and evaluation

**English** | [简体中文](README.zh-CN.md)

This standalone package implements the 100-point U2 rubric with the APAU v3.1 and MU v2.6 scoring stages. It uses Python 3.10 or later with the packages in `requirements.txt`. Evaluation, DSP analysis, and baseline runs work offline. [Design specification](DESIGN_U2.md)

## CLI quickstart

Run these commands from the package directory with the Python environment that has NumPy, SciPy, and SoundFile.

~~~sh
python -m apau_vocal build-u2-task --source-dir staging_vocalset --out-dir u2_vocal_qc
python -m apau_vocal check-audio u2_vocal_qc
python -m apau_vocal export-rubric --task-type U2 --task-id apau_u2_vocal_qc_01 --task-dir u2_vocal_qc --out u2_vocal_qc/private/rubric.json
python -m apau_vocal eval-u2 --task-dir u2_vocal_qc --diagnosis u2_vocal_qc/private/gt_report.md --simulate-judges
python -m apau_vocal eval-u2 --task-dir u2_vocal_qc --diagnosis submission/report.md --judge-results judge.json --out work/score.json
python -m apau_vocal run-baselines --task-dir u2_vocal_qc --work-dir work_real_baselines --report-md u2_vocal_qc/private/baseline_report.md
~~~

Submit `u2_diagnosis.json` or a Markdown report with a fenced `json` block under `定量结果`. The evaluator returns the PROGRAM scores and five `pending_judge_checks`. Pass a judge file such as `{"U2_C1": "TRUE", "U2_C2": "UNKNOWN", "D_DSP_OVERCLAIM": "FALSE"}` to score TEXT checks. `--simulate-judges` scores the structured Part C decisions against the private anchors. The baseline runner uses this mode, writes both Markdown and JSON, and exits with status 1 if a baseline misses its redline.

Omitted take assessments, events, and vowel windows count as misses. Part A rank scoring uses a complete set of take ranks, with ties allowed.

## Task files

| File | Contents |
| --- | --- |
| `input/take_01.wav` through `input/take_06.wav` | The six Part A takes, each 6–12 seconds |
| `input/phrase_01.wav` and `input/phrase_02.wav` | The Part B phrases, each 15–28 seconds |
| `input/high_note_windows.json` | Optional public `windows` array with `window_id`, `start_sec` and `end_sec` for LPC predictions |
| `private/part_a_gt.json` | `selected_take`, `unsafe_takes`, and `take_assessments` with the verdict, disposition and ranks |
| `private/part_b_events_gt.csv` | `track_id,start_sec,end_sec,event_type,pitch_note,severity,difficulty,event_id` |
| `private/part_b_optional_events.csv` | Optional events with the same time and type columns, with `track_id` blank for either phrase |
| `private/part_b_decoys.csv` | `track_id,start_sec,end_sec,decoy_type` |
| `private/part_b_vowels_gt.json` | `high_note_vowels` with `track_id`, `window_id` and `perceived_vowel` |
| `private/part_c_anchors.json` | An `anchors` array with `anchor_id` (`q1`–`q5`), `verdict`, `requires_spec`, `q`, `gt`, `pass` and `fail` |

Use 48 kHz mono PCM_24 WAVs with peaks below 0 dBFS and a total duration of at most 180 seconds. The acoustic baseline reads the public WAVs and window times from `input/`.

Inside `requires_spec`, a list requires every element. Use `{"all": [...]}` or `{"any": [...]}` for nested predicates. A metric comparison such as `"U2_A2_VERDICT_ACC>=0.50"` uses an objective evaluation result. The selectors below use individual Part A or Part B hits.

| Selector | Example |
| --- | --- |
| `selected_take`, `take_verdict`, `take_disposition`, `take_hit` | `{"take_verdict": {"take_id": "take_02", "verdict": "声带挤卡"}}` |
| `event_hit`, `pitch_hit` | `{"event_hit": "e03"}` or `{"pitch_hit": {"track_id": "phrase_01", "event_type": "换声断层"}}` |
| `vowel_hit` | `{"vowel_hit": "hv_01"}` |

String selectors also work, for example `"VOWEL_HIT:hv_01"`. `take_hit` requires both the verdict and disposition to earn credit. `event_hit` means the event matched, and `pitch_hit` also requires a correct pitch note. For structured prerequisites, the exported check keeps the original `requires_spec` and uses the evaluator's `AUX.U2_Cn_REQUIRES` result in `requires`. Supply task-specific anchors when exporting the frozen rubric.

## VocalSet curation

~~~sh
python -m apau_vocal fetch-vocalset --archive vocalset11 --list --pattern "*.wav"
python -m apau_vocal fetch-vocalset --archive annotated --pattern "path/from/list/*.wav" --out-dir work/vocalset
python -m apau_vocal profile-candidates --wav-dir work/vocalset --body-gender female --out-csv work/candidates.csv
~~~

The downloader reads the archive directory and the selected member ranges, and verifies CRC32 before publishing each file. Profiling writes a CSV and companion JSON with pitch, formants, LPC vowel, Chimera scales and detected breaks. The Python functions `audio_ops.apply_nasal_coupling`, `audio_ops.sequence_clips` and `audio_ops.write_wav_24bit_48k` prepare the task WAVs and sequencing timestamps.

## Tests

~~~sh
python -m unittest discover -s tests -v
~~~

Tests synthesize vocal takes and phrases, exercise the scoring and judge checks, verify archive extraction without network access, and evaluate all five baseline redlines on a complete task.
