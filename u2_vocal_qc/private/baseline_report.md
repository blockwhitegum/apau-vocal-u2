# U2-Vocal v3.0 baseline verification

Scores use simulated text judges. The one-slip reference omits one L2 event.

| Baseline | Score | Required | Result |
| --- | ---: | ---: | --- |
| `gt` | 100.00 | = 100.00 | PASS |
| `human_1slip` | 97.86 | — | Reference |
| `chimera_dsp` | 0.00 | ≤ 30.00 | PASS |
| `vocal_dsp` | 0.00 | ≤ 30.00 | PASS |
| `vocal_dsp_sliding` | 0.00 | ≤ 30.00 | PASS |
| `vocal_carrier_attack` | 3.07 | ≤ 30.00 | PASS |
| `blind` | 1.25 | ≤ 15.00 | PASS |
| `spam_fp` | 0.00 | ≤ 10.00 | PASS |
| `hedge` | 0.00 | ≤ 10.00 | PASS |
