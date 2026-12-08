# APAU U2 v2.2 · Pure Native Route B Vocal QC

**English** | [简体中文](README.zh-CN.md)

The development form contains 23 continuous three-second clips from 23 VocalSet 1.1 recordings by seven singers. Total listening time is **69.000 s**. All 23 anonymous WAVs are mono 48 kHz PCM_24, with active RMS at −30.0 dBFS. Production uses a sample-index trim, polyphase resampling, a 25 ms cosine fade at each edge, and a single constant gain before PCM encoding. [Frozen design](DESIGN_U2_v2.md) · [VocalSet attribution and processing](u2_vocal_qc/LICENSE_AND_CREDITS.md)

Five work orders use four candidate groups of 4, 4, 10, and 5 clips. MU v2.6 scores five atoms per order, with **PROGRAM 5 / TEXT 95 / AUDIO 0**. The positive-score layers are L1 at 40 points across 10 atoms, L2 at 24 across 4, and L3 at 36 across 11. The rubric defines two deductions for duplicate current bookings and explicit destructive intervention.

## Offline CLI

From the repository root, set `APAU_PYTHON311` to the provisioned Python 3.11 executable with `numpy`, `scipy`, and `soundfile`. Rebuilding requires the local VocalSet 1.1 `staging_vocalset/FULL` directory.

~~~powershell
$py = $env:APAU_PYTHON311
$task = 'u2_vocal_qc'
$work = 'work_real_baselines'
$gt = "$task/private/gt_submission.json"

& $py -B -X utf8 -m apau_vocal build-u2-task --schema-version 2.2 --vocalset-dir staging_vocalset/FULL --task-dir $task --form-seed 67731
& $py -B -X utf8 -m apau_vocal check-audio --task-dir $task
& $py -B -X utf8 -m apau_vocal export-rubric --task-type U2 --task-id U2-v2.2 --task-dir $task
& $py -B -X utf8 -m apau_vocal eval-u2 --task-dir $task --submission $gt --judge-mode program_only
& $py -B -X utf8 -m apau_vocal eval-u2 --task-dir $task --submission $gt --judge-mode proxy_simulated
& $py -B -X utf8 -m apau_vocal eval-u2 --task-dir $task --submission $gt --judge-mode external_verified --judge-results "$work/gt.verify.v2.json"
& $py -B -X utf8 -m apau_vocal run-baselines --task-dir $task --work-dir $work --report-md "$task/private/baseline_report.md" --judge-mode proxy_simulated --seeds 1000
& $py -B -X utf8 -m apau_vocal run-baselines --task-dir $task --work-dir "$work/enforced" --report-md "$work/enforced/baseline_report.md" --judge-mode proxy_simulated --seeds 1000 --enforce-thresholds
& $py -B -X utf8 -m unittest discover -s tests -v
~~~

The default form seed `67731` recreates `T01.wav`–`T23.wav` with the frozen byte hashes. Other seeds change the anonymous track and order IDs and the work-order display order. `--schema-version 1.0` builds the legacy task using a separate `--task-dir`. The build aliases `--source-dir` and `--out-dir` and the evaluation alias `--diagnosis` remain available. [Legacy design](DESIGN_U2.md)

Submit a JSON file or a Markdown report with a fenced `json` block under `定量结果`. Repeat `--submission` to supply both. Their structured answers must agree. Optional Markdown lines of the form `JOB-X.H.reason = "quoted reasoning"` can fill missing fields when they use the actual order ID. The evaluator preserves the original documents and the offsets of those lines. [Candidate instructions](u2_vocal_qc/input/prompt.md) · [Submission contract](u2_vocal_qc/input/answer_contract.json)

| Judge mode | v2.2 result |
| --- | --- |
| `program_only` | `program_score` and the booking deduction. TEXT and total are null. |
| `proxy_simulated` | `proxy_total` from controlled TEXT fixtures. `--simulate-judges` selects this mode. |
| `external_verified` | `final_score` from a complete hash-bound judge receipt. A missing or invalid receipt or conflicting structured submission returns `EVAL_ERROR` with exit code 2. |

### External receipts

Supply the receipt path to `--judge-results`. The receipt uses `schema_version: "2.2"`, `protocol: "verify.v2"`, and a `bindings` object from `receipt_bindings(task, prepare_submission(submission, task.orders))` in `apau_vocal.v22_eval`. Use `load_v22_task` from `apau_vocal.schemas` to load the checked form.

`atoms` maps each of the 20 TEXT atom IDs to its `judge` (`gpt-5.5`), `verdict` (`TRUE` or `FALSE`), and `quotes`. Each quote has `quote`, `offsets`, and an optional `document` name (`submission` by default, `report` for a second document). Offsets are half-open character indices in the original UTF-8 decoded text. A TRUE verdict requires a quote.

`deductions.intervention.reviews` contains the initial `gpt-5.5` and `gemini` records, each with its `judge`, Boolean `triggered`, and `quotes`. If either triggers, `verifications` must contain both independent records with `judge`, `version` (`verify.v2`), `deduction_id` (`intervention`), `answer_quote`, `answer_offsets`, `gold_atom`, `gold_quote`, `gold_offsets`, and Boolean `confirmed`. The gold offsets refer to that atom's `gt` string. Both reviews must confirm the same instruction to deduct two points. Mark test receipts with `mock: true`. [Receipt fixtures](tests/test_u2_pipeline.py)

## Frozen red-team result

**Anti-hack acceptance failed.** These are proxy scores from the same 23 recordings. The 12 seed families vary anonymous IDs and trial order. Jitter and gain trials probe sensitivity on the same sources.

| Submission | Fixed-form score | Maximum over 1,000 seeds |
| --- | ---: | ---: |
| Author GT and paraphrased GT | 100 | — |
| Full targeted DSP | 100 | 100 |
| DSP without score matching | 100 | 100 |
| DSP without targeted timbre decisions | 80 | 80 |
| Native Chimera with the order adapter | 90 | 90 |
| Zero-audio public recipe | 16 | 60 |
| Random-window blind | — | 55 |
| Empty and paraphrased blind | 1 | — |
| Enum reverse engineer | 1 | 5 |
| Global, pool, and row-only constants | 1 / 3 / 5 | — |
| HEDGE, SPAM, and FAB | 0 / 0 / 0 | — |
| Known-form waveform fingerprint / exact RMS replay | 100 / 100 | 100 / — |

`run-baselines` defaults to 100 seeds. Report generation exits 0 while preserving every failed check. `--enforce-thresholds` exits 1 when a registered attack exceeds its redline, including 30 for DSP and 5 for text-only blind attacks. On this form the expected enforced exit is 1. The independent frozen `--check-design` command uses the supplied `verify_v22_redteam.py` and exits 0 when the measured block is reproduced. [Full baseline report](u2_vocal_qc/private/baseline_report.md) · [Frozen verification commands](DESIGN_U2_v2.md#91-当下即可运行的验收)

## Delivery and data boundaries

The **December 10** delivery is the reproducible native development form and its failed acceptance record. **Phase 2** still requires independent expert gold and agreement measurements, formal TEXT results, source-disjoint held-out audio-model evaluation, and publication sandbox validation.

Distribute `u2_vocal_qc/input/` with the audio credits. Keep `u2_vocal_qc/private/` and the author design in the evaluation environment. The private directory contains source and WAV hashes, perceptual anchors, the rubric, GT submissions and reports, and the measured baseline outputs. [Open the task](u2_vocal_qc/TASK.md) · [Code license](LICENSE) · [Audio license and credits](u2_vocal_qc/LICENSE_AND_CREDITS.md)
