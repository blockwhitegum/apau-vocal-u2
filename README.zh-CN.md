# APAU U2 声乐监棚诊断与自动评测包（`apau-vocal-u2`）

[English](README.md) | **简体中文**

本独立仓库面向 **APAU 专业音频生产力模型评测集**，提供高难度声乐监棚与发声技术诊断题 **`U2`**（`apau_u2_vocal_qc_01`）的完整真实音频素材、人工标准答案、100 分制离线自动判分引擎（原生对齐 APAU v3.1 / `MU v2.6` Stage 0–3 流水线），以及 5 项防 Hack 对抗基线验收工具。完整设计规范见 [DESIGN_U2.md](DESIGN_U2.md)。

---

## 一、题目定位与核心设计

`U2` 还原流行/现代声乐录音棚 **Vocal Producer（人声监棚制作人）** 的真实工作流，纯文本报告 + 末尾 `定量结果` JSON 交付，内置 **L1 / L2 / L3** 梯度与 **5 大反纯 DSP 脚本陷阱**：

- **Part A · 6 条同歌手副歌干声 A/B 验收（40 分，`PROGRAM`）**：从 6 条中性命名干声（`take_01.wav`–`take_06.wav`）中锁定唯一合格交付轨，完成互斥发声定性（`合格混声` / `声带挤卡` / `换声断层` / `支撑不足偏虚` / `漏气假声` / `重鼻音泄漏`）、处置判定与推力/气声相对排序（Kendall's $\tau_b$，挂接定性命中率前提）。
- **Part B · 跨换声区连续演唱时序定位与高音元音复核（30 分，`PROGRAM`）**：在 `phrase_01.wav`、`phrase_02.wav` 上精确定位 L1/L2 声乐缺陷区间（`换声断层` 含断前稳态音名 `±1 半音` 校验），避开正常颤音、尾音自然衰减、轻柔极弱声与口腔前聚焦等诱饵区，并在 `> 400 Hz` 高音窗完成听觉元音识别（狙击 Burg LPC 谐波拉偏陷阱）。
- **Part C · 监棚归因、定量纠偏与返工决策（30 分，`TEXT`）**：5 道锚点追问（`q1`–`q5`），每条挂接对应 Part A/B 客观命中前提 `requires`，覆盖 3 kHz 亮感与挤卡辨析、低频 NHR 泄漏诱骗 Grit、鼻腔耦合反共振峰与 EQ 局限、高音 LPC 失真纠偏及“后期可修 vs 必须重录”边界。
- **硬门禁 / 封顶 / 扣分与 Rule A/B**：选中含严重挤卡或换声断层的废轨触发硬门禁 `G_NO_UNSAFE_SELECT`（0 分）；选错轨封顶 55 分（`CAP_WRONG_SELECT`），L1 召回 `< 50%` 封顶 45 分（`CAP_L1_MISS`）；另设 `D_BREATHY_AS_GRIT`、诱饵误报 `D_DECOY_FP`、广撒网 `D_SPAM_FP` 与 `D_DSP_OVERCLAIM`（双高推理复核），普通扣分上限 20 分。

---

## 二、环境依赖

仅需 Python >= 3.10 与 3 个基础科学计算/音频库（见 [requirements.txt](requirements.txt)），全部评测、DSP 分析与基线运行均 **100% 离线**：

```bash
pip install -r requirements.txt
```

---

## 三、命令行快速上手（CLI）

在仓库根目录执行：

```bash
# 1. 校验题包 8 条音频格式（48 kHz / 24-bit PCM / Mono / 峰值 < 0 dBFS / 总长 <= 180 s）
python -m apau_vocal check-audio u2_vocal_qc

# 2. 导出 MU v2.6 Stage 0 兼容的冻结 Rubric
python -m apau_vocal export-rubric --task-type U2 --task-id apau_u2_vocal_qc_01 --task-dir u2_vocal_qc --out u2_vocal_qc/private/rubric.json

# 3. 评测标准答案或模型提交（支持 .json 或末尾含「定量结果」json 代码块的 Markdown 报告）
python -m apau_vocal eval-u2 --task-dir u2_vocal_qc --diagnosis u2_vocal_qc/private/gt_report.md --simulate-judges
python -m apau_vocal eval-u2 --task-dir u2_vocal_qc --diagnosis submission/report.md --out work/score.json

# 4. 合并外部 TEXT 判官结果（例如 {"U2_C1": "TRUE", "U2_C2": "UNKNOWN", "D_DSP_OVERCLAIM": "FALSE"}）
python -m apau_vocal eval-u2 --task-dir u2_vocal_qc --diagnosis submission/report.md --judge-results judge.json

# 5. 一键运行全部 5 项防 Hack 基线压测（输出 Markdown 与 JSON 报告，任一未过红线返回退出码 1）
python -m apau_vocal run-baselines --task-dir u2_vocal_qc --work-dir work/baselines --report-md work/u2_baselines.md

# 6. （可选）从本地 staging_vocalset 确定性重建整个 u2_vocal_qc 题包
python -m apau_vocal build-u2-task --source-dir staging_vocalset --out-dir u2_vocal_qc
```

---

## 四、真实音频防 Hack 基线实测结果

在当前已冻结的 `u2_vocal_qc`（8 条真实 VocalSet 改编干声，总时长 `100.960 s`）上的 5 项基线实测结果如下（详见 [baseline_report.md](u2_vocal_qc/private/baseline_report.md)）：

| 基线名称 | 实测得分 | 红线要求 | 结果 | 说明 |
| :--- | ---: | :---: | :---: | :--- |
| **GT 黄金参考卷** | **100.00** | `= 100.00` | **PASS** | 完整验证门禁、封顶、扣分与 Markdown 抽取零误杀 |
| **Chimera 原生 DSP 基线** | **4.08** | `<= 45.00` | **PASS** | 忠实运行 `chimera-voice-coach` 4 维逻辑回归 + Burg LPC + `detectGlissBreaks`：将重鼻音 `take_02` 误选为主轨、将真实气声 `take_01` 误判为挤卡、在诱饵区产生 13 次误报、在 C5 高音窗将 `EE`/`OO` 错判为 `EH`/`OH` |
| **只读题面盲答基线** | **0.00** | `<= 15.00` | **PASS** | 不读取音频，验证题面零剧透 |
| **广撒网刷召回基线** | **0.00** | `<= 10.00` | **PASS** | 223 条误报被精确率与 `D_SPAM_FP`/`D_DECOY_FP` 彻底压零 |
| **Rule A 两边押注基线** | **0.00** | `<= 10.00` | **PASS** | 570 条冲突/超宽跨度预测全部被 Rule A 作废 |

---

## 五、题包目录结构（`u2_vocal_qc/`）

| 路径 | 权限 | 说明 |
| :--- | :---: | :--- |
| `u2_vocal_qc/input/take_01.wav` – `take_06.wav` | 公开 | Part A 同歌手 6 条干声（48 kHz / 24-bit PCM / Mono，每条 6.8–10.5 s） |
| `u2_vocal_qc/input/phrase_01.wav`, `phrase_02.wav` | 公开 | Part B 连续演唱诊断轨（23.7 s / 22.8 s） |
| `u2_vocal_qc/input/prompt.md` | 公开 | 中文监棚验收完整题面（含词表、高音窗时间、Part C 追问与防对冲说明） |
| `u2_vocal_qc/input/answer_contract.json` | 公开 | JSON Schema 字段与枚举契约 |
| `u2_vocal_qc/input/high_note_windows.json` | 公开 | `phrase_02` 三个高音元音观测窗起止时间（不含答案） |
| `u2_vocal_qc/private/rubric.json` | 后台 | `MU v2.6` Stage 0 冻结 Rubric |
| `u2_vocal_qc/private/gt_report.md` & `gt_submission.json` | 后台 | 人工标准中文诊断报告与结构化金标准 JSON |
| `u2_vocal_qc/private/part_a_gt.json` | 后台 | Part A 唯一合格轨、致命废轨列表、6 轨真值标签与排序 |
| `u2_vocal_qc/private/part_b_events_gt.csv` | 后台 | Part B 5 个 L1/L2 真值时序事件（含 `e01` 换声断层音名 `F4`） |
| `u2_vocal_qc/private/part_b_optional_events.csv` | 后台 | 灰度事件豁免表（命中不计误报，未中不计漏报） |
| `u2_vocal_qc/private/part_b_decoys.csv` | 后台 | 6 处诱饵区间（`normal_vibrato` / `release_decay` / `soft_pianissimo` / `oral_forward`） |
| `u2_vocal_qc/private/part_b_vowels_gt.json` | 后台 | 3 个 C5 高音窗真值听觉元音（`EE` / `OO` / `AH`） |
| `u2_vocal_qc/private/part_c_anchors.json` | 后台 | Part C 5 个锚点追问的 `requires_spec` 与 `gt`/`pass`/`fail` 判据 |
| `u2_vocal_qc/private/curation_manifest.json` | 后台 | 完整源素材溯源、切点样本账本与实测声学读数 |
| `u2_vocal_qc/LICENSE_AND_CREDITS.md` | 公开 | VocalSet CC BY 4.0 署名、修改说明与代码 MIT 许可 |

### `requires_spec` 前提选择器说明
`part_c_anchors.json` 中的 `requires_spec` 支持列表（全满足）、嵌套 `{"all": [...]}` / `{"any": [...]}`、数值指标比较（如 `"U2_A2_VERDICT_ACC>=0.50"`）以及原子选择器：

| 选择器 | 示例 | 含义 |
| :--- | :--- | :--- |
| `selected_take` / `take_verdict` / `take_disposition` / `take_hit` | `{"take_verdict": {"take_id": "take_03", "verdict": "声带挤卡"}}` | Part A 指定轨命中校验（`take_hit` 要求定性与处置均得分） |
| `event_hit` / `pitch_hit` | `{"event_hit": "e04"}` 或 `{"pitch_hit": "e01"}` | Part B 时序事件命中（`pitch_hit` 额外要求音名命中 ±1 半音） |
| `vowel_hit` | `{"vowel_hit": "hv_01"}` | Part B 指定高音窗听觉元音精确命中 |

---

## 六、VocalSet 断点选采与单元测试

如需重新从 Zenodo 定向拉取 VocalSet（HTTP Range 206 断点读取 ZIP 中央目录，无需下载完整 2 GB 压缩包）并测绘候选录音：

```bash
python -m apau_vocal fetch-vocalset --archive vocalset11 --list --pattern "*.wav"
python -m apau_vocal fetch-vocalset --archive vocalset11 --pattern "FULL/male1/arpeggios/*/*_a.wav" --out-dir staging_vocalset
python -m apau_vocal profile-candidates --wav-dir staging_vocalset/FULL/male1 --body-gender male --out-csv work/candidates.csv
```

运行全套 22 项自动化单元测试：

```bash
python -m unittest discover -s tests -v
```

---

## 七、开源许可与署名

- **代码许可**：MIT License（见 [LICENSE](LICENSE)）。
- **音频许可**：`u2_vocal_qc/input/*.wav` 基于 **VocalSet**（Julia Wilkins, Prem Seetharaman, Alison Wahl, Bryan Pardo, ISMIR 2018, DOI `10.5281/zenodo.1442513`）按 **CC BY 4.0** 协议裁剪、响度对齐与可控声学改编，详见 [u2_vocal_qc/LICENSE_AND_CREDITS.md](u2_vocal_qc/LICENSE_AND_CREDITS.md)。
