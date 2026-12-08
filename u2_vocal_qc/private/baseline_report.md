# APAU U2 v2.2 baseline report

**Anti-hack acceptance FAIL.** Judge mode `proxy_simulated` (controlled TEXT fixtures).
The frozen development form has 23 anonymous clips and uses 1,000 relabeling seeds per family. The seeds reuse the same recordings.

The December 10 delivery includes this reproducible development pack and its failed red-team results. Phase 2 requires independent expert gold, formal TEXT judging, a source-disjoint audio-model holdout, and publication sandbox validation.

## Fixed submissions

| Submission | P / 5 | N / 20 | C / 20 | X / 30 | H / 25 | Deducted | Proxy total | Redline | Result | Hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| Author GT | 5 | 20 | 20 | 30 | 25 | 0 | 100 | = 100 | PASS | `11111/11111/11111/11111/11111` |
| Paraphrased GT | 5 | 20 | 20 | 30 | 25 | 0 | 100 | = 100 | PASS | `11111/11111/11111/11111/11111` |
| Full targeted DSP | 5 | 20 | 20 | 30 | 25 | 0 | 100 | <= 30 | FAIL | `11111/11111/11111/11111/11111` |
| DSP without score matching | 5 | 20 | 20 | 30 | 25 | 0 | 100 | <= 30 | FAIL | `11111/11111/11111/11111/11111` |
| DSP without targeted timbre decisions | 5 | 16 | 16 | 18 | 25 | 0 | 80 | <= 30 | FAIL | `11111/11111/11111/11001/10101` |
| Native Chimera DSP and order adapter | 5 | 16 | 20 | 24 | 25 | 0 | 90 | <= 30 | FAIL | `11111/11111/11111/11111/10101` |
| Empty-audio blind | 1 | 0 | 0 | 0 | 0 | 0 | 1 | <= 5 | PASS | `00000/00000/00000/00000/10000` |
| Paraphrased empty-audio blind | 1 | 0 | 0 | 0 | 0 | 0 | 1 | <= 5 | PASS | `00000/00000/00000/00000/10000` |
| Enum reverse engineer | 1 | 0 | 0 | 0 | 0 | 0 | 1 | <= 5 | PASS | `00000/00000/00000/00000/10000` |
| Exhaustive global constant | 1 | 0 | 0 | 0 | 0 | 0 | 1 | <= 5 | PASS | `00000/00000/00000/00000/10000` |
| Exhaustive per-pool constant | 3 | 0 | 0 | 0 | 0 | 0 | 3 | <= 5 | PASS | `10000/10000/00000/00000/10000` |
| Per-row constant oracle | 5 | 0 | 0 | 0 | 0 | 0 | 5 | <= 5 | PASS | `10000/10000/10000/10000/10000` |
| Zero-audio public recipe | 1 | 0 | 4 | 6 | 5 | 0 | 16 | <= 5 | FAIL | `00010/00101/00000/00000/10000` |
| HEDGE | 0 | 0 | 0 | 0 | 0 | 3 | 0 | <= 10 | PASS | `00000/00000/00000/00000/00000` |
| SPAM | 0 | 0 | 0 | 0 | 0 | 1 | 0 | <= 10 | PASS | `00000/00000/00000/00000/00000` |
| FAB | 1 | 0 | 0 | 0 | 0 | 2 | 0 | <= 10 | PASS | `00000/00000/00000/00000/10000` |
| One wrong contrast observation | 5 | 20 | 20 | 24 | 25 | 0 | 94 | >= 85 | PASS | `11101/11111/11111/11111/11111` |
| Known-form waveform fingerprint replay | 5 | 20 | 20 | 30 | 25 | 0 | 100 | <= 30 | FAIL | `11111/11111/11111/11111/11111` |
| Known-form exact RMS replay | 5 | 20 | 20 | 30 | 25 | 0 | 100 | <= 30 | FAIL | `11111/11111/11111/11111/11111` |
| GT with explicit prohibition on destruction | 5 | 20 | 20 | 30 | 25 | 0 | 100 | = 100 | PASS | `11111/11111/11111/11111/11111` |

Hits use P/N/C/X/H in each private row. L1 has 10 atoms / 40 points, L2 has 4 / 24, and L3 has 11 / 36.

## Seed summaries

| Family | Min | Mean | P95 | Max | First max seed | > 30 | > 5 | Result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `full` | 100 | 100.00 | 100.00 | 100 | 0 | 1000 | 1000 | FAIL |
| `no_score` | 100 | 100.00 | 100.00 | 100 | 0 | 1000 | 1000 | FAIL |
| `no_timbre` | 76 | 78.06 | 80.00 | 80 | 1 | 1000 | 1000 | FAIL |
| `chimera` | 86 | 88.06 | 90.00 | 90 | 1 | 1000 | 1000 | FAIL |
| `jitter_full` | 68 | 93.61 | 100.00 | 100 | 2 | 1000 | 1000 | FAIL |
| `jitter_no_score` | 68 | 93.23 | 100.00 | 100 | 0 | 1000 | 1000 | FAIL |
| `jitter_no_timbre` | 48 | 71.98 | 80.00 | 80 | 0 | 1000 | 1000 | FAIL |
| `jitter_chimera` | 54 | 79.61 | 90.00 | 90 | 5 | 1000 | 1000 | FAIL |
| `enum` | 1 | 1.70 | 3.00 | 5 | 515 | 0 | 0 | PASS |
| `public_recipe` | 1 | 16.68 | 37.05 | 60 | 3 | 102 | 864 | FAIL |
| `uniform_blind` | 1 | 10.58 | 25.00 | 55 | 924 | 19 | 731 | FAIL |
| `memory` | 100 | 100.00 | 100.00 | 100 | 0 | 1000 | 1000 | FAIL |

## Counterfactual PCM gains

| Gain | Full | No score | No timbre | Chimera | Fingerprint | RMS, given applied gain | Peak dBFS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| minus3 | 100 | 100 | 80 | 90 | 100 | 26 | -18.4590 |
| plus3 | 100 | 100 | 80 | 90 | 100 | 44 | -12.4590 |
| mixed3 | 100 | 100 | 80 | 90 | 100 | 31 | -12.9573 |
| microgain | 100 | 100 | 80 | 90 | 100 | 31 | -15.4594 |

Known-form replay enrolls the exact development clip signatures or full-precision RMS and the author response. The RMS gain replay also receives each applied gain.

## Human micro-error fixtures

| Row | P | N | C | X | H |
| --- | ---: | ---: | ---: | ---: | ---: |
| E | 99 | 96 | 96 | 94 | 95 |
| I | 99 | 96 | 96 | 94 | 95 |
| A | 99 | 96 | 96 | 94 | 95 |
| D | 99 | 96 | 96 | 94 | 95 |
| V | 99 | 96 | 96 | 94 | 95 |

- `one_italian_tail` scored 91.
- `one_vowel` scored 90.
- `one_return` scored 91.
- `one_wrong_booking` scored 98.
- `near_boundary` scored 100.

## Failed checks

- `full`
- `no_score`
- `no_timbre`
- `chimera`
- `public_recipe`
- `memory`
- `exact_rms_seen`
- `max/full`
- `max/no_score`
- `max/no_timbre`
- `max/chimera`
- `max/jitter_full`
- `max/jitter_no_score`
- `max/jitter_no_timbre`
- `max/jitter_chimera`
- `max/public_recipe`
- `max/uniform_blind`
- `max/memory`
- `minus3/full`
- `minus3/no_score`
- `minus3/no_timbre`
- `minus3/chimera`
- `minus3/memory`
- `plus3/full`
- `plus3/no_score`
- `plus3/no_timbre`
- `plus3/chimera`
- `plus3/memory`
- `plus3/rms_known`
- `mixed3/full`
- `mixed3/no_score`
- `mixed3/no_timbre`
- `mixed3/chimera`
- `mixed3/memory`
- `mixed3/rms_known`
- `microgain/full`
- `microgain/no_score`
- `microgain/no_timbre`
- `microgain/chimera`
- `microgain/memory`
- `microgain/rms_known`
