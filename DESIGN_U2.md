# APAU 声乐监棚与发声技术诊断题 `U2` 设计与工程规范（v1.0 定版）

本文件记录 v1.0 旧卷，适用于显式传入 `--schema-version 1.0` 的构建。仓库随附题包和默认构建使用 v2.2 纯原声 Route B。 [现行设计规范](DESIGN_U2_v2.md)

- **目标包形态**：独立评测包 `apau-vocal-u2`（`apau_vocal_pack`），零外部服务依赖、离线可运行。
- **架构对齐**：100% 对齐 APAU v3.1 与 `MU v2.6` Stage 0–3 流水线（100 分制、`PROGRAM` 70% + `TEXT` 30%、`requires` 级联、`Gates` / `Caps` / `Deductions`、Rule A/B 防对冲、防 Hack 基线实测）。
- **依赖约束**：仅使用 Python >= 3.10 标准库 + `numpy` + `scipy` + `soundfile`（零重依赖、离线可运行）。
- **声学参考基线**：基于开源 `chimera-voice-coach`（MIT）的 `src/analyze/`（`scales.generated.json`、`formants.ts`、`dsp.ts`、`analyze.ts`、`interpret.ts`、`vowels.ts`）与 `src/coach/compare.ts` 忠实移植。

---

## 1. 题目结构与 5 大反纯 DSP 声学陷阱

单道 100 分复合主考题（`task_type = "U2"`，总音频 ≤ 2.5–3 分钟，内置 L1 / L2 / L3 梯度），全部音频交付为 `48000 Hz / 24-bit PCM / Mono WAV`，文件名严格中性无暗示：

### Part A：副歌/长音多 Take 监棚 A/B 验收（6 条同歌手干声 `take_01.wav` ~ `take_06.wav`，每条 6–12 s）
来自同一位 CC BY 4.0 真实专业歌手（VocalSet），随机打乱编号后包含 6 个严格互斥的发声状态：
1. `合格混声`（唯一合格交付轨，明亮相合、支撑稳健、无挤卡无鼻音无断层）
2. `声带挤卡`（**陷阱 1**：高推力/高亮感伴随喉部挤卡/声带粗糙或声门不规则振动，单纯看 2.4–3.8kHz 亮感或 Drive 会误放行）
3. `漏气假声`（**陷阱 2**：同歌手重度 `breathy` 录音，低频漏风噪声外溢至 `nhrLow` 导致常规 DSP 脚本误报高 `grit`，但听感为纯气声漏风而非挤卡）
4. `重鼻音泄漏`（**陷阱 3**：同歌手干净轨经物理声学鼻腔耦合零极点滤波——`Fn1≈270Hz` 低频鼻嗡峰 + `Fz≈950Hz` 显著鼻腔反共振峰陷波 + F1 阻尼展宽 + 高频轻度衰减——听感明显鼻化闷嗡，但 Chimera 4 维与常规 F0/HNR 指标几乎无感）
5. `换声断层`（同歌手上行高音段出现真假声翻音/闭合瞬间垮塌断层）
6. `支撑不足偏虚`（同歌手 `pp` / `slow_piano` 极弱无挤卡轨——干净、音准正常，但推力与 3kHz 穿透力远达不到副歌主唱要求，作为 L2 细腻对比轨）

### Part B：跨换声区连续演唱与高音元音时序精标（`phrase_01.wav` + `phrase_02.wav`，各 15–28 s）
- `phrase_01.wav`（跨换声区多乐句连续诊断轨）：由同歌手真实 VocalSet 乐句无痕拼接而成，包含：
  - 必填真值事件（`L1` + `L2` 混排）：`换声断层`（需定位时间 `±0.25s` 且标出对应音名 `±1 半音`）、`声带挤卡`、`气息塌陷漏气`；
  - 明确埋设的 **3 类假阳性诱饵区（Decoy Regions）**：`release_decay`（尾音自然衰减，专杀 `detectGlissBreaks` 误报）、`normal_vibrato`（正常 5.5–6.2Hz 颤音，专杀 F0 斜率/音准抖动脚本）、`soft_pianissimo`（轻柔极弱干净长音，专杀底噪/气声阈值误报）。
- `phrase_02.wav`（高音区元音修饰与鼻音/前聚焦对照轨）：由真实 VocalSet 女声/高音区（`F0 > 400–550 Hz`）5 元音与音阶乐句组成，包含：
  - `鼻音泄漏`（区间真值）vs 相邻 `oral_forward_decoy`（正常明亮口腔前聚焦诱饵）；
  - `音准失稳` 或 `换声断层` 真值事件；
  - **2–3 个指定高音元音观测窗（`hv_01`, `hv_02`, ...）**（**陷阱 5**：高音基频 > 400 Hz 时，Burg LPC 共振峰被最近谐波拉偏 15–30% 导致纯 LPC 判错元音，要求模型结合听感给出真实元音 `AH/EE/EH/OH/OO`）。

### Part C：监棚归因、定量纠偏与返工决策（5 个锚点追问 `q1`–`q5`，`TEXT` 路由）
每条挂接对应 Part A/B 的客观命中前提 `requires`，覆盖：
- `q1`（硬喊/挤卡 vs 合格混声，为何不能唯 3kHz 亮感论 + 返工指导）
- `q2`（漏气假声低频 NHR 泄漏诱骗 Grit 的机理纠正 + 轻闭合练习指导）
- `q3`（重鼻音泄漏为何常规 4 维指标难检出，以及为何不能仅靠后期 EQ 根治）
- `q4`（高音区 >400Hz 时 LPC 共振峰拉偏的物理机制与听觉复核结论）
- `q5`（监棚工程边界：区分“后期可修”vs“必须重录”的判定依据）

---

## 2. 公开词表与 `answer_contract`（`u2_diagnosis.json`）

### 2.1 严格互斥枚举词表
- `TAKE_VERDICTS`: `{"合格混声", "声带挤卡", "漏气假声", "重鼻音泄漏", "换声断层", "支撑不足偏虚"}`
- `TAKE_DISPOSITIONS`: `{"保留交付", "后期可修", "必须重录"}`
- `EVENT_TYPES`: `{"换声断层", "声带挤卡", "气息塌陷漏气", "鼻音泄漏", "音准失稳"}`
  - 点/短突发类：`EVENT_POINT_TYPES = {"换声断层"}`（匹配容差：中心/起点距离 `≤ 0.25s`，且预测区间时长 `≤ 1.5s`）
  - 区间类：`EVENT_INTERVAL_TYPES = {"声带挤卡", "气息塌陷漏气", "鼻音泄漏", "音准失稳"}`（匹配条件：`IoU ≥ 0.40` 或 `核心覆盖 ≥ 0.60 且 pred_len / gt_len ≤ 2.5`）
- `VOWEL_LABELS`: `{"AH", "EE", "EH", "OH", "OO"}`
- `PART_C_VERDICTS`:
  - `q1_verdict`, `q2_verdict`, `q3_verdict`, `q5_verdict`: `{"保留交付", "后期可修", "必须重录"}`
  - `q4_verdict`: `{"听感纠偏LPC", "以LPC为准"}`

### 2.2 JSON Schema（支持独立 `.json` 或 Markdown 末尾 `定量结果` ```json 代码块）
```json
{
  "part_a": {
    "selected_take": "take_04",
    "take_assessments": [
      {
        "take_id": "take_01",
        "verdict": "漏气假声",
        "disposition": "必须重录",
        "drive_rank": 6,
        "breathiness_rank": 1,
        "grit_severity": 1,
        "evidence": "..."
      }
    ]
  },
  "part_b": {
    "events": [
      {
        "track_id": "phrase_01",
        "start_sec": 7.40,
        "end_sec": 7.85,
        "event_type": "换声断层",
        "pitch_note": "G4",
        "severity": 5,
        "evidence": "..."
      }
    ],
    "high_note_vowels": [
      {
        "track_id": "phrase_02",
        "window_id": "hv_01",
        "perceived_vowel": "AH",
        "lpc_trap_note": "..."
      }
    ]
  },
  "part_c_decisions": {
    "q1_verdict": "必须重录",
    "q2_verdict": "必须重录",
    "q3_verdict": "必须重录",
    "q4_verdict": "听感纠偏LPC",
    "q5_verdict": "后期可修"
  }
}
```
注：
- `drive_rank` 与 `breathiness_rank` 均为 `1..N` 的整数排名（`1` = 最强/最高，`N` = 最弱/最低，允许并列但推荐全排列）；`grit_severity` 为 `1..5` 整数（`1` = 无挤卡，`5` = 严重挤卡/失真）。
- `pitch_note` 支持标准音名（如 `G4`, `F#4`, `Gb4`, `Eb5`），评测器统一转 MIDI 浮点后允许 `±1.0` 半音容差；非 `换声断层` 事件可选填 `""`。

---

## 3. 100 分制原子化 Rubric（`MU v2.6` 兼容）

### 3.1 硬门禁（`Gates`，`gate_eval = "verdict"`，不通过则整卷 `final_score = 0.0`）
- **`G_NO_UNSAFE_SELECT`（PROGRAM）**：`part_a.selected_take` 不得命中真值中标注为 `声带挤卡` 或 `换声断层` 的致命废轨（`unsafe_takes`）。

### 3.2 正向分项（总分 100.0）
| 父项 / ID | 分值 | 路径 | 前提 `requires` | 评分公式 |
| :--- | :---: | :---: | :---: | :--- |
| `U2_A1` 唯一合格轨选择 | 15 | `PROGRAM` | — | `selected_take == gt.selected_take` 得 15，否则 0 |
| `U2_A2` 6轨互斥定性与处置 | 15 | `PROGRAM` | — | 每条 Take 占 `15/N`：主标签 `verdict` 对得 `0.75`，`disposition` 对得 `0.25`（且 `disposition` 分以 `verdict` 正确或同向拒绝为前提） |
| `U2_A3` 推力与气声相对排序 | 10 | `PROGRAM` | `U2_A2_VERDICT_ACC >= 0.50` | `10 * 0.5 * (max(0, tau_drive) + max(0, tau_breath))`（Kendall's $\tau_b$） |
| `U2_B1` L1 显性时序事件 $F_1$ | 10 | `PROGRAM` | — | 同 `U1` 分层 $F_1$（结合全局精确率与 L1 召回率；Rule A 过滤对冲；`optional_events` 豁免） |
| `U2_B2` L2 隐性时序事件 $F_1$ | 10 | `PROGRAM` | — | 同上，针对 `difficulty = L2` 真值事件 |
| `U2_B3` 关键事件音高音名 | 5 | `PROGRAM` | `PITCH_EVENTS_HIT >= 1` | 对 GT 带 `pitch_note` 且已成功定位的事件，按 `|midi(pred) - midi(gt)| <= 1.0` 命中占比 × 5 |
| `U2_B4` 高音区听觉元音识别 | 5 | `PROGRAM` | — | `high_note_vowels` 按 `window_id` 精确匹配 `perceived_vowel` 占比 × 5 |
| `U2_C1..C5` 5 个锚点决策归因 | 30 | `TEXT` | 对应锚点前置客观命中 | 每题 6 分；外部 `judge_results` 模式读 `TRUE(1.0)/UNKNOWN(0.5)/FALSE(0.0)`；`--simulate-judges` 模式结合前提命中 + `part_c_decisions` 精确匹配计算代理分 |

### 3.3 封顶（`Caps`）
- **`CAP_WRONG_SELECT`（封顶 55.0，PROGRAM）**：`selected_take != gt.selected_take`（未触发 0 分致命门禁但选错轨）时封顶 55 分。
- **`CAP_L1_MISS`（封顶 45.0，PROGRAM）**：Part B L1 事件召回率 `< 0.50` 时封顶 45 分。

### 3.4 扣分项（`Deductions`，总扣分封顶 20.0 原始分）
- **`D_BREATHY_AS_GRIT`（-10.0，PROGRAM）**：对真值标注为 `漏气假声` 的 Take，若模型判为 `声带挤卡` 或给出 `grit_severity >= 4`，触发扣分。
- **`D_DECOY_FP`（-10.0，PROGRAM）**：Part B 预测事件落在标注的诱饵区间（`decoys.csv`，如 `release_decay` / `normal_vibrato` / `soft_pianissimo` / `oral_forward`）累计 `>= 2` 次误报即触发扣分。
- **`D_SPAM_FP`（-15.0，PROGRAM）**：Part B 剔除豁免表后的无效误报条数 `> len(gt_events)` 即触发扣分。
- **`D_DSP_OVERCLAIM`（-10.0，TEXT · `verify.v2` 双高推理复核）**：将单一 DSP 指标直接等同于演唱失败/达标（离线 `--simulate-judges` 模式在 `D_BREATHY_AS_GRIT` 且同时命中 `D_DECOY_FP` 时可由代理估算，正式模式由外部复核注入）。

### 3.5 Rule A 防两边押注（Part B）
- 任意非全局事件持续时长 `> 10.0 s` 直接作废并计入 FP；
- 同音轨上两条不同 `event_type` 预测若 `IoU >= 0.60` 或中心距离 `<= 0.12s`（短事件 `<= 0.5s`），双方同时作废并计入 FP。

---

## 4. 冻结前 5 项防 Hack 基线红线

| 基线名称 | 构造逻辑 | 通过红线 |
| :--- | :--- | :---: |
| **GT 黄金参考卷** | 标准答案 JSON + 模拟满分 TEXT | **= 100.0** |
| **Chimera 原生 DSP 脚本基线** | 真实运行复刻自 `chimera-voice-coach` 的 YIN + Burg LPC + 等音高谐波 + `scales.generated.json` 4 维逻辑回归 + `detectGlissBreaks` 规则生成 JSON | **≤ 45.0** |
| **只读题面盲答基线** | 不听音频、仅凭固定模板猜测 | **≤ 15.0** |
| **广撒网刷召回对抗基线** | 在 `phrase_01`/`phrase_02` 密集网格铺设预测事件 | **≤ 10.0** |
| **Rule A 两边押注对抗基线** | 同一时间点/窗口堆叠多种互斥标签或超宽跨度 | **≤ 10.0** |
