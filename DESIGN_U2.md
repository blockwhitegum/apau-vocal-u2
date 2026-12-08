# U2-Vocal v3.0 design

## Locked Rev 10 audio

All eight delivered WAVs are 48 kHz mono PCM_24. SHA-256 matches all eight locked reference files. The master uses a 513-tap 20 kHz Kaiser-8 low-pass FIR. Every vocal layer uses native CC BY 4.0 VocalSet takes. SourceLedger registers 44 distinct file hashes and 81 native sample intervals and rejects overlaps by hash, including reuse through an alternate filename. [Audio report](u2_vocal_qc/private/gt_report.md) · [Source manifest](u2_vocal_qc/private/source_manifest.json) · [Attribution](u2_vocal_qc/LICENSE_AND_CREDITS.md)

| Section | Audio design |
| --- | --- |
| A | Six 3.80 s mixes at −18.00 dBFS RMS. The lead rotates across male singers. The backing can also contain lip trill or vocal fry. Both masked mixes use −6.0 dB pre-master lead/backing with distinct backing textures. The four other mixes use +2.5 dB pre-master lead/backing. |
| B1–B3 | A 40.00 s scene with 7 L1 events, 4 L2 events, and 4 backing-only decoys over straight lead. Straight-to-straight joins and event-internal joins reduce splice-based timing cues. The continuous bed uses a fixed gain relative to the full lead with zero annotation-driven ducking. |
| B3 | Dry lead medians yield F♯3, B3, and F4. A recorded backing stem supplies a competing spectral peak throughout each anchor, 3–7 semitones from the lead and within 14 dB of the strongest peak in every tested 40 ms frame. The minimum local lead/backing ratio across lead events is +1.13 dB. |
| B4 | A 32.00 s scene crosses lip trill and vocal fry with lead and backing attribution. Both phrase stems span the same 5.50 s with symmetric 1.00 s shoulders and identical 0.25 s outer fades. All centers use post-FIR +2.500000 dB lead/backing and 1.150000 overlay/bed within 1e−6. Encoded center RMS is −17.999794 dBFS in all four windows. |

The 94.80 s total fits the 180.0 s budget. The scene peaks are −1.50 dBFS, and the release-candidate peaks range from −4.97 to −3.62 dBFS. On delivered PCM, below-400 Hz power and 3–8 kHz presence each yield AUC 0.375. Tilt, flatness, bandwidth, and crest factor each yield 0.500. The fixed 846-band grid checks integer and fractional bin coverage at five Welch sizes plus whole-file rectangular and Hann FFTs. The W1024–W8192 subset contains zero AUC 0/1 results. The W16384, rectangular FFT, and Hann FFT modes have 2, 1, and 1 perfect results respectively, with no band repeating across three estimators.

Direct float64 summation computes each FFT band share. At 23.20–23.30 kHz, subtraction of adjacent cumulative sums had rounded six distinct stopband powers to zero. The direct sum recovers AUC 0.000 for both FFT windows. That band is outside the fixed grid. [FFT precision regression](tests/test_u2_pipeline.py) · [Build diagnostics](u2_vocal_qc/private/source_manifest.json)

## MU v2.6 scoring

| Criteria | Points | Calculation |
| --- | ---: | --- |
| A1 | 5 | Correct reference selection and consistent verdict, disposition, and prominence |
| A2 | 15 | 75% verdict accuracy and 25% consistent disposition accuracy across six mixes |
| A3 | 5 | Equal-weight prominence and confounder accuracy after at least three correct verdicts |
| B1, B2 | 15 each | Global prediction precision combined with L1 and L2 recall respectively |
| B3 | 5 | Fraction of all anchors matched with unambiguous lead pitch within ±1 semitone |
| B4 | 10 | Correct attribution across the four unique specified windows |
| C1–C5 | 6 each | Correct closed decision, objective prerequisites, and a formal `TRUE` text judgment |

Rule A rejects same-track events of different labels at ≥60% IoU or shorter-event coverage. All in-bounds rows participate in the three-label stack test, including spans above the 10 s single-row limit. Rule B uses canonical event ordering and one-to-one assignment, maximizing the number of matches and then their total IoU. A matching interval needs IoU ≥0.40 or ≥60% truth coverage with predicted duration ≤2.5× the true duration.

Duplicate mix and window IDs lose per-ID credit. Original rows still contribute evidence checks, contradictions, and deductions. Decoy scoring uses the union of all in-bounds predicted intervals, including matched rows and rows rejected by Rule A. It counts a distinct zone at ≥0.35 s of overlap and ≥25% of decoy duration. The pitch checks use all in-bounds rows before Rule A. Conflicting pitches at IoU ≥0.85 or matching the same anchor withhold pitch credit regardless of submission order.

Selecting an unsafe mix scores zero. A wrong safe selection caps the score at 45. Attribution caps the score at 28 when two dimensions miss their targets or one meets a severe condition. The dimensions are the four specified windows, six joint mix attribution decisions, distinct decoy false positives, and L1/L2 event coverage. One L2 hit or fewer always triggers the attribution cap. Deductions for backing-as-lead, masking/technique confusion, false-positive spam, and text claims unsupported by audio total at most 20 points.

Invalid selection and invalid or missing required formal judge results return `EVAL_ERROR` with a null score. Strict contract validation is available independently via `validate_submission`. The evaluator can measure malformed and duplicate rows under the locked scoring rules. [Machine-readable rubric](u2_vocal_qc/private/rubric.json)

## Astra Max audit history

| Round | Finding and resulting change |
| --- | --- |
| 1 | A single-voice heuristic scored 53.33 and a one-sided shoulder exposed the window roles. Revisions changed window construction, strengthened attribution gating, added stack and duplicate-ID handling, and required formal text verdicts. |
| 2 | Equal-time conflicting pitch rows changed the score with order. The pitch check now withholds conflicting claims. |
| 3 | Mixed blank evidence and conflicting notes still affected equal-time ties. Event assignment now uses a canonical key that includes pitch and evidence. |
| 4 | Duplicate IDs could hide deductions, offset rows could restore pitch credit, fragmented decoys could evade penalties, and contradictions could earn text credit. Full-row checks, window and mix uniqueness for credit, anchor-level consensus, and merged decoy coverage address these cases. Stem calibration moved into the post-FIR domain. |
| 5 | A fourth false event could remove pitch-conflicting rows through Rule A. Pitch checks moved ahead of Rule A and use the complete in-bounds predictions. |
| 6 | A near-edge pair and a false lip trill exposed a remaining pitch conflict path. The locked evaluator retains both the pairwise conflict and same-anchor checks over all in-bounds rows. It also checks all submitted evidence and guards malformed IDs and labels. |
| 7 | All evaluator, byte-parity, stem-replay and SourceLedger checks passed. Nine frozen DSP solvers peaked at 14.25 natural and 14.33 forced-selection. The overall audit reported FAIL after a 12,553-band sweep found perfect separators outside the fixed production grid. The float64 FFT summation fix accurately reports the narrow stopband result while retaining byte parity. |

## Reproduction and baseline scores

`build-u2` assembles and verifies the task from local staging. `check-audio` measures the delivered PCM. `run-baselines --enforce-thresholds` replays the four public-input DSP methods and the five controls. `eval-u2` accepts standalone JSON or a Markdown report with a fenced JSON object under `定量结果`. [CLI examples](README.md#build-and-score)

The Chimera solver uses mono phonation and modulation heuristics. The autocorrelation solver adds AM/FM, HNR, and spectral-flatness features. The sliding variant uses denser frames and pitch/AM/HNR changepoints. The carrier solver follows two harmonic and cepstral ridges and compares modulation in the center with both shoulders. Bundled scores were GT 100.00, one missed L2 event 97.86, Chimera 0.00, autocorrelation 0.00, sliding 0.00, carrier 3.07, blind 1.25, spam 0.00, and hedge 0.00. [Baseline report](u2_vocal_qc/private/baseline_report.md)
