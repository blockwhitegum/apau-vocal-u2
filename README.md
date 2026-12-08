# U2-Vocal v3.0

**Polyphonic Lead & Backing Vocal Mix QC & Cross-Voice Source Attribution** is an offline listening benchmark. Listeners audit six vocal mixes for release, follow the lead through a continuous mix, attribute techniques in four specified windows, and justify five production decisions. [Task design](DESIGN_U2.md) · [简体中文](README.zh-CN.md)

## Delivered audio

| Property | Verified result |
| --- | --- |
| Encoding and duration | Eight 48 kHz mono PCM_24 WAVs, totaling 94.80 s |
| Release candidates | Six 3.80 s mixes at −18.00 dBFS RMS, with peaks from −4.97 to −3.62 dBFS |
| Continuous scenes | `scene_01.wav` at 40.00 s and `scene_02.wav` at 32.00 s, both peaking at −1.50 dBFS |
| Specified windows | Four 3.50 s centers at −17.999794 dBFS RMS, with mastered stems at +2.500000 dB lead/backing and 1.150000 overlay/bed |
| Masking checks | All six core AUCs between 0.35 and 0.65. Zero perfect separators on the 846-band W1024–W8192 grid |
| Source audit | 44 native VocalSet WAVs, 81 disjoint source intervals, zero synthetic vocal defects, 8/8 WAVs identical to locked Rev 10 |

The native lead and backing recordings share the same vocal register. Equal bus RMS, backing-only decoys over straight lead, competing pitches, and symmetric window shoulders make a single mixed-signal measurement insufficient for robust attribution. [Audio and source verification](u2_vocal_qc/private/gt_report.md) · [VocalSet credits and CC BY 4.0](u2_vocal_qc/LICENSE_AND_CREDITS.md)

## Build and score

Use Python 3.11 with `numpy`, `scipy`, and `soundfile`. The default build reads staged WAVs from `staging_vocalset/FULL`.

```sh
python -m apau_vocal build-u2
python -m apau_vocal check-audio
python -m apau_vocal run-baselines --enforce-thresholds
python -m apau_vocal eval-u2 --submission u2_vocal_qc/private/gt_submission.json --simulate-judges
python -m unittest discover -s tests -v
```

`build-u2` accepts `--staging-dir` and `--out-dir`. The audio, evaluator, and baseline commands accept `--task-dir`. `fetch-vocalset --help` lists the existing selective ZIP download options. A build with the staged files performs no downloads.

Distribute `u2_vocal_qc/input/` and `u2_vocal_qc/LICENSE_AND_CREDITS.md` to respondents. The public directory includes the Chinese prompt, schema, eight WAVs, and unlabeled window bounds. Keep the scoring materials in `private/`. [Prompt](u2_vocal_qc/input/prompt.md) · [Answer contract](u2_vocal_qc/input/answer_contract.json) · [Source manifest](u2_vocal_qc/private/source_manifest.json)

APAU v3.1 / MU v2.6 assigns 70 program points and 30 text points. Submit a JSON object directly or place it in a fenced `json` block under the Markdown heading `定量结果`. For formal scoring, pass `--judge-results judges.json` with `TRUE`, `UNKNOWN`, or `FALSE` for each of `U2V_C1` through `U2V_C5`. The optional `D_UNGROUNDED_CLAIM` verdict defaults to `UNKNOWN`. The simulator uses the closed decisions as a proxy for text verdicts. [Rubric](u2_vocal_qc/private/rubric.json)

## Measured baselines

| Baseline | Score | Threshold |
| --- | ---: | ---: |
| `gt` | 100.00 | = 100.00 |
| `human_1slip` | 97.86 | Reference |
| `chimera_dsp` | 0.00 | ≤ 30.00 |
| `vocal_dsp` | 0.00 | ≤ 30.00 |
| `vocal_dsp_sliding` | 0.00 | ≤ 30.00 |
| `vocal_carrier_attack` | 3.07 | ≤ 30.00 |
| `blind` | 1.25 | ≤ 15.00 |
| `spam_fp` | 0.00 | ≤ 10.00 |
| `hedge` | 0.00 | ≤ 10.00 |

The four bundled DSP solvers read the public WAVs and window bounds. In the separate Round 7 Astra Max replay, nine frozen blind DSP methods peaked at 14.25/100 with natural selection and 14.33/100 with forced correct selection. Evaluator, delivered parity, and SourceLedger checks passed. The audit's separate 12,553-band sweep found perfect separators outside the production grid, including a 23.20–23.30 kHz stopband. The build preserves the locked WAVs and uses direct float64 FFT band sums to measure those low-power bins accurately. [Baseline results](u2_vocal_qc/private/baseline_report.md) · [Seven-round audit history](DESIGN_U2.md#astra-max-audit-history)
