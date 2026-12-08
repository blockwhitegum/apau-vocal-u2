# APAU U2 v2.2 · 纯原声 Route B 声乐质检

[English](README.md) | **简体中文**

开发卷从七位歌手的 23 份 VocalSet 1.1 原录中各取一段连续三秒，共 **23 条、69.000 秒**。匿名 WAV 统一为单声道 48 kHz PCM_24，活性 RMS 为 −30.0 dBFS。处理包括源样本索引截取、一次多相重采样、首尾各 25 ms 余弦淡化，以及写入 PCM 前的单一恒增益。 [冻结规范](DESIGN_U2_v2.md) · [VocalSet 署名和处理披露](u2_vocal_qc/LICENSE_AND_CREDITS.md)

五张工单使用四个候选池，数量为 4、4、10、5。MU v2.6 按每单五个原子评分，配比为 **PROGRAM 5 / TEXT 95 / AUDIO 0**。L1 为 10 项、40 分，L2 为 4 项、24 分，L3 为 11 项、36 分。扣分针对重复实交和明确指示销毁原录的行为。

## 离线 CLI

在仓库根目录运行。将 `APAU_PYTHON311` 指向已配备 `numpy`、`scipy` 和 `soundfile` 的指定 Python 3.11。重建需使用本地 VocalSet 1.1 的 `staging_vocalset/FULL` 目录。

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

默认卷种子 `67731` 重建 `T01.wav`–`T23.wav`，逐轨字节哈希与冻结表一致。其他种子更换匿名轨号、订单号和工单展示顺序。使用 `--schema-version 1.0` 和独立的 `--task-dir` 构建旧卷。构建兼容 `--source-dir` 和 `--out-dir`，评分兼容 `--diagnosis`。 [旧版规范](DESIGN_U2.md)

可以提交 JSON，或在 Markdown 报告「定量结果」标题下提交带 `json` 标记的代码块。重复传入 `--submission` 可以同时提供两份交件，结构化内容须一致。正文可用实际订单 ID 标识待补抽字段，格式如 `JOB-X.H.reason = "复议理由"`。评分记录保留原文和对应的字符偏移。 [公开题面](u2_vocal_qc/input/prompt.md) · [答案契约](u2_vocal_qc/input/answer_contract.json)

| 判官模式 | v2.2 输出 |
| --- | --- |
| `program_only` | `program_score` 与双占扣分。TEXT 与总分为 null。 |
| `proxy_simulated` | 受控正文代理分 `proxy_total`。`--simulate-judges` 选择此模式。 |
| `external_verified` | 完整哈希绑定回执计算 `final_score`。缺返、错引、绑定不符或两份结构化提交冲突均为 `EVAL_ERROR`，退出码 2。 |

正式回执使用 `verify.v2`，固定题包、金标、提交、判官配置和提示哈希，包含 20 项 TEXT 裁决及逐字引用。干预项由两位判官初审，任一方触发就须提供两份带原文和金标偏移的复核。两位都确认同一指令才扣两分。测试回执标记 `mock: true`。 [回执字段说明](README.md#external-receipts) · [回执测试](tests/test_u2_pipeline.py)

## 冻结红队结果

**防 Hack 准入失败。** 以下为同卷代理结果。1,000 种子覆盖 12 个攻击族，复用同一批 23 条录音。抖动和增益反事实使用同一批源录。

| 答卷 | 固定卷分数 | 1,000 种子最高 |
| --- | ---: | ---: |
| 作者 GT 与同义正文 | 100 | — |
| 完整定向 DSP | 100 | 100 |
| 削弱乐谱匹配 | 100 | 100 |
| 削弱定向音色决策 | 80 | 80 |
| 原生 Chimera 加工单适配 | 90 | 90 |
| 零音频工单套话加猜窗 | 16 | 60 |
| 随机窗盲猜 | — | 55 |
| 空音频常规与同义盲答 | 1 | — |
| 反推枚举 | 1 | 5 |
| 全卷、分池与逐行常数 | 1 / 3 / 5 | — |
| HEDGE、SPAM、FAB | 0 / 0 / 0 | — |
| 已知卷指纹 / 全精度 RMS 回放 | 100 / 100 | 100 / — |

`run-baselines` 默认运行 100 个种子。正常生成报告退出 0，报告保留所有失败项。`--enforce-thresholds` 在任一攻击超过红线时退出 1，其中 DSP 红线为 30，纯文本盲答红线为 5。本卷的预期强制验收退出码为 1。用随题的 `verify_v22_redteam.py` 运行 `--check-design` 可逐字核对冻结实测块，一致时退出 0。 [完整基线报告](u2_vocal_qc/private/baseline_report.md) · [冻结验证命令](DESIGN_U2_v2.md#91-当下即可运行的验收)

## 交付与发布范围

**12 月 10 日**交付可复现的原声开发卷和失败验收记录。**Phase 2** 需完成独立专家金标和一致率评估、正式 TEXT 裁决、源录不相交的留出音频模型评测，以及公开发布沙箱验收。

外发 `u2_vocal_qc/input/` 时随附音频署名。`private/` 和出题设计仅供评测端使用。私有目录含样本级清单、感知锚点、评分表、参考答卷与红队报告。 [打开题目](u2_vocal_qc/TASK.md) · [代码许可](LICENSE) · [音频许可和署名](u2_vocal_qc/LICENSE_AND_CREDITS.md)
