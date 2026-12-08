# U2-Vocal v3.0

**多声部人声混音质检与跨声部技法归属审计**是一项离线听辨基准。考生审核六条候选混音，跟听连续母带中的前景主唱，判断四个指定窗中的技法属于哪一声部，并以可复核的听感证据说明五项工程决策。 [设计说明](DESIGN_U2.md) · [English](README.md)

## 交付音频

| 项目 | 实测结果 |
| --- | --- |
| 格式及总时长 | 八条 48 kHz 单声道 PCM_24 WAV，共 94.80 秒 |
| Part A 候选轨 | 六条各 3.80 秒，RMS 均为 −18.00 dBFS，峰值为 −4.97 至 −3.62 dBFS |
| 连续母带 | `scene_01.wav` 为 40.00 秒，`scene_02.wav` 为 32.00 秒，两条的峰值均为 −1.50 dBFS |
| 指定窗 | 四个 3.50 秒中心段 RMS 均为 −17.999794 dBFS，母带滤波后各窗主伴比为 +2.500000 dB，伴唱叠加层与铺底 RMS 比为 1.150000 |
| 掩蔽检查 | 六项核心 AUC 均严格介于 0.35 和 0.65，846 个频带在 W1024–W8192 下的完美分隔数为零 |
| 溯源 | 44 个 VocalSet 原生录音文件、81 段互不重叠的素材区间、零合成人声缺陷，八条 WAV 与锁定 Rev 10 逐字节一致 |

前景主唱与伴唱共享音区。连续母带安排平直主唱上的伴唱诱饵和同频带竞争谱峰。指定窗为两个声部设置等长、对称的前后延伸，并匹配中心段响度和主伴比。 [实测真值报告](u2_vocal_qc/private/gt_report.md) · [CC BY 4.0 授权及署名](u2_vocal_qc/LICENSE_AND_CREDITS.md)

## 构建与评测

使用 Python 3.11 和已安装的 `numpy`、`scipy`、`soundfile`。默认从 `staging_vocalset/FULL` 离线读取本地素材。

```sh
python -m apau_vocal build-u2
python -m apau_vocal check-audio
python -m apau_vocal run-baselines --enforce-thresholds
python -m apau_vocal eval-u2 --submission u2_vocal_qc/private/gt_submission.json --simulate-judges
python -m unittest discover -s tests -v
```

`build-u2` 支持 `--staging-dir` 和 `--out-dir`。音频检查、评分和基线支持 `--task-dir`。如需查看可选的远端 ZIP 定向获取参数，可运行 `python -m apau_vocal fetch-vocalset --help`。

向考生分发 `u2_vocal_qc/input/` 和 `u2_vocal_qc/LICENSE_AND_CREDITS.md`。题面、合同、八条 WAV 与无标签时间窗均在公开目录中，真值、诱饵、评分表与素材清单在 `private/`。 [中文题面](u2_vocal_qc/input/prompt.md) · [答题合同](u2_vocal_qc/input/answer_contract.json)

APAU v3.1 / MU v2.6 的程序评分占 70 分，文本评审占 30 分。提交独立 JSON，或在 Markdown 的 `定量结果` 标题下提交带 `json` 标记的围栏代码块。正式评测通过 `--judge-results judges.json` 提供 `U2V_C1` 至 `U2V_C5` 的 `TRUE`、`UNKNOWN` 或 `FALSE`。可选的 `D_UNGROUNDED_CLAIM` 默认 `UNKNOWN`。`--simulate-judges` 用闭集选项模拟文本评审。 [完整评分规则](u2_vocal_qc/private/rubric.json)

## 实测基线

| 基线 | 得分 | 门槛 |
| --- | ---: | ---: |
| `gt` | 100.00 | = 100.00 |
| `human_1slip` | 97.86 | 参考值 |
| `chimera_dsp` | 0.00 | ≤ 30.00 |
| `vocal_dsp` | 0.00 | ≤ 30.00 |
| `vocal_dsp_sliding` | 0.00 | ≤ 30.00 |
| `vocal_carrier_attack` | 3.07 | ≤ 30.00 |
| `blind` | 1.25 | ≤ 15.00 |
| `spam_fp` | 0.00 | ≤ 10.00 |
| `hedge` | 0.00 | ≤ 10.00 |

四个内置 DSP 基线只读取公开 WAV 和指定窗时间。Astra Max 第七轮独立回放的九种盲测 DSP 方法，自选标杆最高 14.25/100，强制选中正确标杆最高 14.33/100。该轮通过了评估器、交付音频一致性和 SourceLedger 验证。在独立的 12,553 频带扫描中，生产网格以外仍存在完美分隔频带，其中一处为 23.20–23.30 kHz。构建保留锁定音频，并用 float64 对 FFT 频带直接求和。 [基线报告](u2_vocal_qc/private/baseline_report.md) · [七轮审计记录](DESIGN_U2.md#astra-max-audit-history)
