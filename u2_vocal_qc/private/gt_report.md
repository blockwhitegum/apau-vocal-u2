# U2 v2.2 作者参考

本参考来自冻结的局部素材、乐谱和最终波形。独立专家听审和正式 TEXT 裁决属于 Phase 2。

## J7924

- P · Dispatch T14.
- N · The G3 stream tail is relatively steady and fits under narration.（T14 at 1.69–2.57 s）
- C · The same low stream tail has repeated periodic pitch motion.（T21 at 1.69–2.57 s）
- X · Compare the frication entering the vowel on the same word in both takes.（T14 at 1.38–1.58 s; T21 at 1.32–1.52 s）
- H · Removing narration makes the periodic tail suitable for the exposed line.（T21 at 1.69–2.57 s）

## J7945

- P · Dispatch T02.
- N · The A4 ben tail has periodic pitch motion after the landing.（T02 at 1.74–2.45 s）
- C · The same high ben tail is relatively steady.（T11 at 1.74–2.45 s）
- X · Both takes trace the same written descent before the sustained endings diverge.（T02 at 0.98–1.56 s; T11 at 1.00–1.62 s）
- H · The steadier tail at the same pitch suits the guide.（T11 at 1.74–2.45 s）

## J6240

- P · Dispatch T05.
- N · The airy continuous /a/ turn returns to G3 at about 2.490 s, inside the main tolerance.（T05 at 2.32–2.73 s）
- C · The competing turn returns to the same note earlier, at about 2.220 s.（T23 at 2.02–2.44 s）
- X · The alternative reaches C4 later but returns to G3 earlier and holds the crest for less time.（T05 at 1.01–1.45 s; T23 at 1.22–1.66 s）
- H · Retain the main turn and reserve the earlier return for the simultaneously called backup.（T23 at 2.02–2.44 s）

## J6428

- P · Dispatch T23.
- N · Either accepted ornament alternates between two pitch centers.（T09 or T22 at 0.67–1.57 s）
- C · This ornament has recurrent level dips near a single pitch center.（T20 at 1.05–1.98 s）
- X · Contrast the movement between notes with recurring level dips near one note.（T09 or T22 at 0.67–1.57 s; T20 at 1.05–1.98 s）
- H · The outside master frees the main turn, whose return is closer to the backup target.（T05 at 2.32–2.73 s）

## J9269

- P · Dispatch pickup.
- N · The author's reference is high /i/. The fixed meter reads EH in this window.（T04 at 0.35–0.95 s）
- C · The author's reference is high /e/. The same EH reading agrees in this window.（T13 at 0.35–0.95 s）
- X · Relate the shared EH label for /i/ and /e/ to wider spacing of sampled harmonics at high F0.（T04 at 0.35–0.95 s; T13 at 0.35–0.95 s）
- H · The low /u/ agrees with OO. Keep the locked high /i/ and record only the missing low /i/.（T15 at 0.35–0.95 s）

## 定量结果

```json
{
  "J9269": {
    "dispatch": [
      "pickup"
    ],
    "N": {
      "evidence": [
        {
          "track": "T04",
          "span": [
            0.53,
            0.77
          ],
          "text": "ee vowel. meter differs. "
        }
      ],
      "reason": ""
    },
    "C": {
      "evidence": [
        {
          "track": "T13",
          "span": [
            0.53,
            0.77
          ],
          "text": "eh vowel. meter agrees. "
        }
      ],
      "reason": ""
    },
    "X": {
      "evidence": [
        {
          "track": "T04",
          "span": [
            0.53,
            0.77
          ],
          "text": "ee vowel. widely spaced harmonics. "
        },
        {
          "track": "T13",
          "span": [
            0.53,
            0.77
          ],
          "text": "eh vowel. widely spaced harmonics. "
        }
      ],
      "reason": "same meter label covers two vowels"
    },
    "H": {
      "evidence": [
        {
          "track": "T15",
          "span": [
            0.53,
            0.77
          ],
          "text": "oo vowel. meter agrees. "
        }
      ],
      "reason": "retain the high layer and order low ee only"
    }
  },
  "J6428": {
    "dispatch": [
      "T23"
    ],
    "N": {
      "evidence": [
        {
          "track": "T09",
          "span": [
            1.0,
            1.24
          ],
          "text": "alternates between pitch centers. "
        }
      ],
      "reason": ""
    },
    "C": {
      "evidence": [
        {
          "track": "T20",
          "span": [
            1.395,
            1.635
          ],
          "text": "repeated level dips. "
        }
      ],
      "reason": ""
    },
    "X": {
      "evidence": [
        {
          "track": "T09",
          "span": [
            1.0,
            1.24
          ],
          "text": "alternates between pitch centers. "
        },
        {
          "track": "T20",
          "span": [
            1.395,
            1.635
          ],
          "text": "repeated level dips. "
        }
      ],
      "reason": "pitch motion versus amplitude pulses"
    },
    "H": {
      "evidence": [
        {
          "track": "T05",
          "span": [
            2.405,
            2.645
          ],
          "text": "returns to the lower note. "
        }
      ],
      "reason": "outside master frees the first turn"
    }
  },
  "J6240": {
    "dispatch": [
      "T05"
    ],
    "N": {
      "evidence": [
        {
          "track": "T05",
          "span": [
            2.405,
            2.645
          ],
          "text": "returns to the lower note. "
        }
      ],
      "reason": ""
    },
    "C": {
      "evidence": [
        {
          "track": "T23",
          "span": [
            2.11,
            2.35
          ],
          "text": "returns to the lower note. "
        }
      ],
      "reason": ""
    },
    "X": {
      "evidence": [
        {
          "track": "T05",
          "span": [
            1.11,
            1.35
          ],
          "text": "crest on ah. "
        },
        {
          "track": "T23",
          "span": [
            1.32,
            1.56
          ],
          "text": "crest on ah. "
        }
      ],
      "reason": "shorter crest despite its later arrival"
    },
    "H": {
      "evidence": [
        {
          "track": "T23",
          "span": [
            2.11,
            2.35
          ],
          "text": "returns to the lower note. "
        }
      ],
      "reason": "reserve the other turn for the backup"
    }
  },
  "J7924": {
    "dispatch": [
      "T14"
    ],
    "N": {
      "evidence": [
        {
          "track": "T14",
          "span": [
            2.01,
            2.25
          ],
          "text": "stream. nearly level. "
        }
      ],
      "reason": ""
    },
    "C": {
      "evidence": [
        {
          "track": "T21",
          "span": [
            2.01,
            2.25
          ],
          "text": "stream. repeated pitch swings. "
        }
      ],
      "reason": ""
    },
    "X": {
      "evidence": [
        {
          "track": "T14",
          "span": [
            1.36,
            1.6
          ],
          "text": "stream. hiss before the vowel. "
        },
        {
          "track": "T21",
          "span": [
            1.3,
            1.54
          ],
          "text": "stream. hiss before the vowel. "
        }
      ],
      "reason": "align on the consonant"
    },
    "H": {
      "evidence": [
        {
          "track": "T21",
          "span": [
            2.01,
            2.25
          ],
          "text": "stream. repeated pitch swings. "
        }
      ],
      "reason": "uncovered line takes the moving ending"
    }
  },
  "J7945": {
    "dispatch": [
      "T02"
    ],
    "N": {
      "evidence": [
        {
          "track": "T02",
          "span": [
            1.975,
            2.215
          ],
          "text": "ben. repeated pitch swings. "
        }
      ],
      "reason": ""
    },
    "C": {
      "evidence": [
        {
          "track": "T11",
          "span": [
            1.975,
            2.215
          ],
          "text": "ben. nearly level. "
        }
      ],
      "reason": ""
    },
    "X": {
      "evidence": [
        {
          "track": "T02",
          "span": [
            1.15,
            1.39
          ],
          "text": "ben. falls onto the held note. "
        },
        {
          "track": "T11",
          "span": [
            1.19,
            1.43
          ],
          "text": "ben. falls onto the held note. "
        }
      ],
      "reason": "written descent in both"
    },
    "H": {
      "evidence": [
        {
          "track": "T11",
          "span": [
            1.975,
            2.215
          ],
          "text": "ben. nearly level. "
        }
      ],
      "reason": "guide gets the steadier reading"
    }
  }
}
```
