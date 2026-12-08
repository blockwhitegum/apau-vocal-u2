# U2-Vocal v3.0 reference verification

Ground truth scored **100.00/100** with simulated judges.
SourceLedger verified 81 disjoint intervals across 44 files and SHA-256 hashes.

All 8 WAVs are 48 kHz mono PCM_24, totaling 94.80 s.
The 846-band sweep had 0 perfect W1024–W8192 separators.

| Track | Duration (s) | Peak (dBFS) | RMS (dBFS) |
| --- | ---: | ---: | ---: |
| mix_01 | 3.80 | -3.622 | -18.000 |
| mix_02 | 3.80 | -4.178 | -18.000 |
| mix_03 | 3.80 | -4.138 | -18.000 |
| mix_04 | 3.80 | -4.571 | -18.000 |
| mix_05 | 3.80 | -4.416 | -18.000 |
| mix_06 | 3.80 | -4.973 | -18.000 |
| scene_01 | 40.00 | -1.500 | -17.563 |
| scene_02 | 32.00 | -1.500 | -17.167 |

## Core masking AUCs

- `below_400_hz` = 0.375
- `tilt_above_2500_below_1000` = 0.500
- `spectral_flatness` = 0.500
- `spectral_bandwidth` = 0.500
- `crest_factor` = 0.500
- `presence_3k_8k` = 0.375

## Lead events

| Start–end (s) | Technique | Tier | Pitch | LBR (dB) |
| --- | --- | --- | --- | ---: |
| 1.90–4.15 | 持续气声 | L2 | — | +4.65 |
| 7.15–9.20 | 唇颤音 | L1 | — | +3.75 |
| 9.20–10.50 | 音高震音 | L1 | F#3 | +1.37 |
| 14.60–16.75 | 气泡音 | L1 | — | +3.43 |
| 16.75–19.20 | 二音颤音 | L2 | — | +6.01 |
| 22.30–24.50 | 音高震音 | L1 | B3 | +1.15 |
| 24.50–26.85 | 唇颤音 | L1 | — | +5.15 |
| 26.85–29.05 | 持续气声 | L2 | — | +4.83 |
| 32.30–34.45 | 音高震音 | L1 | F4 | +1.13 |
| 34.45–36.50 | 气泡音 | L1 | — | +4.88 |
| 36.50–38.85 | 二音颤音 | L2 | — | +5.42 |

## Window centers

| Window | Attribution | Encoded RMS (dBFS) | Mastered stem LBR (dB) | Overlay / bed |
| --- | --- | ---: | ---: | ---: |
| tw_01 | 伴奏气泡_主唱平稳 | -17.999794 | +2.500000 | 1.150000 |
| tw_02 | 主唱唇颤_伴奏平稳 | -17.999794 | +2.500000 | 1.150000 |
| tw_03 | 伴奏唇颤_主唱平稳 | -17.999794 | +2.500000 | 1.150000 |
| tw_04 | 主唱气泡_伴奏平稳 | -17.999794 | +2.500000 | 1.150000 |

[Source intervals and mastering diagnostics](source_manifest.json) · [Decoy intervals](decoys.csv) · [Rubric](rubric.json)
