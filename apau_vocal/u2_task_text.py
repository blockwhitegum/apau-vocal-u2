"""Public instructions, the submission contract, and producer notes for the real-audio U2 task."""

from __future__ import annotations

import json

from . import v22_spec as v22
from .schemas import EVENT_TYPES, PART_C_VERDICTS, TAKE_DISPOSITIONS, TAKE_IDS, TAKE_VERDICTS, TRACK_IDS, VOWEL_LABELS


WINDOW_IDS = ("hv_01", "hv_02", "hv_03")
SELECTED_TAKE = "take_04"
DRIVE_ORDER = ("take_04", "take_02", "take_03", "take_05", "take_06", "take_01")
BREATHINESS_ORDER = ("take_01", "take_06", "take_05", "take_03", "take_04", "take_02")

TAKE_NOTES = (
    ("漏气假声", 1, "气流声跟随元音持续，音高轮廓仍可辨，音芯发散。尾部的气声和低频噪声容易被粗糙度指标拾取。"),
    ("重鼻音泄漏", 1, "长音越响越能听见闷嗡与捏鼻感，口腔元音的开阔度收窄，音高和发声连续性大体保留。"),
    ("声带挤卡", 5, "上行和回落的音芯都夹带明显的脉冲粗糙和卡滞，亮的部分也有不规则振动，副歌主轨须重录。"),
    ("合格混声", 1, "上行和回落有连续、集中的音芯，力度增加时仍能维持清楚的元音和稳定的连接，可直接选作副歌主唱。"),
    ("换声断层", 1, "上行后音芯突然跳高并变薄，着力感在很短的时间内掉落，随后接到更散的下行气声。"),
    ("支撑不足偏虚", 1, "软起音与音高走向清楚，粗糙感很轻，持续段的音芯偏薄，主唱所需的承托和穿透不足。"),
)

QUESTIONS = (
    "比较你判为挤卡的演唱和所选主轨。即使约 3 kHz 都有亮感，听哪些线索才能决定挤卡那条的处置？给出一条返录指令。",
    "若一条演唱有持续漏气、同时 Grit 读数偏高，凭什么听辨漏气假声与挤卡？说明低频噪声的影响、对该轨的处置及一项轻闭合练习。",
    "对你判为重鼻音泄漏的唱段，说明鼻腔耦合怎样改变听感、常规四维读数为何可能漏检、EQ 可以做到哪一步，以及你如何处置。",
    "复核三个高音窗的听觉元音。基频高于 400 Hz 时，Burg LPC 的 F1/F2 为何可能拉偏？如标签与听感冲突，你采用哪种判断，依据是什么？",
    "假设某条干净、稳定、原本可交付的 take 只有局部 −25 cents 的音准偏移或 −3 dB 的音量下陷。可否后期挽救，具体怎么做？对照说明换声断层、声带挤卡、重鼻音泄漏为何需要返录。q5_verdict 只填写假设中轻微偏差的处置。",
)


def part_a_truth() -> dict:
    return {
        "selected_take": SELECTED_TAKE,
        "unsafe_takes": ["take_03", "take_05"],
        "take_assessments": [
            {
                "take_id": take_id, "verdict": verdict,
                "disposition": "保留交付" if take_id == SELECTED_TAKE else "必须重录",
                "drive_rank": DRIVE_ORDER.index(take_id) + 1, "breathiness_rank": BREATHINESS_ORDER.index(take_id) + 1,
                "grit_severity": severity, "evidence": evidence,
            }
            for take_id, (verdict, severity, evidence) in zip(TAKE_IDS, TAKE_NOTES)
        ],
    }


def part_c_anchors() -> dict:
    def take(take_id: str, verdict: str) -> dict:
        return {"take_verdict": {"take_id": take_id, "verdict": verdict}}

    rows = (
        ("必须重录", {"all": [take("take_03", "声带挤卡"), {"selected_take": "take_04"}]},
         "take_03 有不规则脉冲、卡滞和音芯断续。take_04 的亮感随稳定音芯延续。用较低音量放松起音，再逐步恢复能量。",
         "比较两条指定演唱，解释 3 kHz 的局限，给出具体减压复唱指令并要求 take_03 重录。",
         "只用亮度或推力定性，或放行有持续挤卡的副歌主轨。"),
        ("必须重录", take("take_01", "漏气假声"),
         "take_01 的连续漏风叠在仍可辨的基音上。低频外溢能量会增加 nhrLow，使 Grit 代理升高。用轻声、短音和轻柔闭合重录。",
         "指出 take_01 的漏风线索和 Grit 误报机理，并给出可执行的不过度加压的闭合练习。",
         "把噪声或 Grit 直接定性为挤卡，或只要求加大气压。"),
        ("必须重录", {"any": [take("take_02", "重鼻音泄漏"), {"event_hit": "e04"}]},
         "take_02 或 e04 的持久鼻嗡与元音空洞感对应鼻腔极点和反共振。四维量对口鼻能量分流缺少专门的量。EQ 可缓和峰值，重度耦合需重新录制。",
         "结合至少一处正确音频证据，说明鼻腔峰、反共振、常规量与 EQ 局限，提出重录指令。",
         "依据高 Press、Ring 或稳定 F0 排除鼻化，或承诺只用 EQ 恢复缺失的元音结构。"),
        ("听感纠偏LPC", {"all": [{"vowel_hit": "hv_01"}, {"vowel_hit": "hv_02"}]},
         "高基频的宽谐波间距让 LPC 包络受少量谐波牵引。hv_01 为 EE，hv_02 为 OO，hv_03 为 AH。",
         "复核至少两个易混窗的听感，解释谐波采样稀疏为何拖偏 F1/F2。",
         "直接采信最近共振峰标签，或忽略两个易混窗的辨听证据。"),
        ("后期可修", {"any": [{"pitch_hit": "e01"}, take("take_06", "支撑不足偏虚")]},
         "干净 take 的轻微局部走音可缓调音高，轻微掉电平可用片段增益或自动化恢复。换声突跳、持续挤卡和重鼻化要求返录。",
         "以局部移调和增益自动化对应两个假设，对照至少一个题内音频证据说明源头问题为何须重录。",
         "对干净素材的小偏差一律返录，或只用移调、压缩、EQ 处置持续发声问题。"),
    )
    return {"anchors": [
        {"anchor_id": f"q{i}", "verdict": verdict, "requires_spec": spec, "q": question, "gt": gt,
         "pass": pass_text, "fail": fail_text}
        for i, (question, (verdict, spec, gt, pass_text, fail_text)) in enumerate(zip(QUESTIONS, rows), 1)
    ]}


def answer_contract() -> dict:
    """Describe the complete public report payload in JSON Schema Draft 2020-12."""
    def obj(**properties: dict) -> dict:
        return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}

    def enum(values) -> dict:
        return {"type": "string", "enum": sorted(values)}

    def roster(item: dict, field: str, ids: tuple[str, ...]) -> dict:
        return {
            "type": "array", "items": item, "minItems": len(ids), "maxItems": len(ids),
            "allOf": [{"contains": {"properties": {field: {"const": identifier}}}} for identifier in ids],
        }

    text = {"type": "string"}
    seconds = {"type": "number", "minimum": 0}
    rank = {"type": "integer", "minimum": 1, "maximum": len(TAKE_IDS)}
    severity = {"type": "integer", "minimum": 1, "maximum": 5}
    note_pattern = "^[A-Ga-g][#b]?-?[0-9]{1,2}$"
    take = obj(
        take_id=enum(TAKE_IDS), verdict=enum(TAKE_VERDICTS), disposition=enum(TAKE_DISPOSITIONS),
        drive_rank={**rank, "description": "1 = 推力最强"}, breathiness_rank={**rank, "description": "1 = 听感气声最高"},
        grit_severity={**severity, "description": "1 = 无可辨挤卡，5 = 严重挤卡"}, evidence=text,
    )
    event = obj(
        track_id=enum(TRACK_IDS), start_sec=seconds, end_sec=seconds, event_type=enum(EVENT_TYPES),
        pitch_note={"anyOf": [{"const": ""}, {"type": "string", "pattern": note_pattern}]},
        severity=severity, evidence=text,
    )
    event.update({
        "description": "时间为成品音轨自身的秒数，0 ≤ start_sec ≤ end_sec ≤ 音轨时长。遵守题面的 Rule A。",
        "if": {"properties": {"event_type": {"const": "换声断层"}}},
        "then": {"properties": {"pitch_note": {"pattern": note_pattern}}},
    })
    vowel = obj(track_id={"const": "phrase_02"}, window_id=enum(WINDOW_IDS), perceived_vowel=enum(VOWEL_LABELS), lpc_trap_note=text)
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "APAU U2 声乐监棚定量结果",
        **obj(
            part_a=obj(selected_take=enum(TAKE_IDS), take_assessments=roster(take, "take_id", TAKE_IDS)),
            part_b=obj(events={"type": "array", "items": event}, high_note_vowels=roster(vowel, "window_id", WINDOW_IDS)),
            part_c_decisions=obj(**{key: enum(values) for key, values in PART_C_VERDICTS.items()}),
        ),
    }


def prompt(windows: list[dict]) -> str:
    def enums(values) -> str:
        return "、".join(f"`{value}`" for value in sorted(values))

    window_lines = "\n".join(
        f"| `{row['window_id']}` | `{row['track_id']}` | {row['start_sec']:.2f} | {row['end_sec']:.2f} |"
        for row in windows
    )
    questions = "\n".join(f"{i}. `q{i}` {question}" for i, question in enumerate(QUESTIONS, 1))
    return f"""# 副歌主唱交付验收

你是流行歌曲的监棚制作人。现在要从六条同一歌手的干声里锁定唯一一条副歌主轨，并给另两条演唱轨做时序质检。交付要求是音芯稳定、换区连续、元音清楚，副歌加力后仍能维持可控的闭合。有持续发声缺陷的素材按返工标准处理。

## Part A · 六条 Take

对比 `take_01.wav` 至 `take_06.wav`，给出唯一的 `selected_take`。逐条填写 `take_id`、一个 `verdict`、一个 `disposition`、`drive_rank`、`breathiness_rank`、`grit_severity` 和一条可复核的 `evidence`。

- `verdict` 仅用 {enums(TAKE_VERDICTS)}。
- `disposition` 仅用 {enums(TAKE_DISPOSITIONS)}。
- 两项排名各为 `1..6` 的整数。`drive_rank` 的 `1` 为实际推力最强，比较音芯、承托和力度连续性。`breathiness_rank` 的 `1` 为可闻气声最高，比较元音持续段的漏气。按六条素材相对排序，确实无法区分时可并列。`grit_severity` 为 `1..5`，`1` 为无可辨挤卡，`5` 为严重挤卡。

## Part B · 时序标注与高音复核

逐段听 `phrase_01.wav` 和 `phrase_02.wav`。在 `events` 中逐条填写 `track_id`、`start_sec`、`end_sec`、`event_type`、`pitch_note`、`severity`、`evidence`。时间从各轨起点计算，单位为秒。对瞬时换声断层圈出短跨度，并以科学音高记法给出断层发生前紧邻的稳定音名，例如 `F#4`。其余事件标出有问题的实际持续区间，音名可填空字符串。`severity` 为 `1..5` 的整数，`5` 为最重。

- `track_id` 仅用 `phrase_01`、`phrase_02`，文件 ID 均省略 `.wav`。
- `event_type` 仅用 {enums(EVENT_TYPES)}。保留正常演唱元素在上下文中的功能，按症状实际影响判断是否报事件。

逐一复核下列高音窗。在 `high_note_vowels` 为每窗填 `track_id`、`window_id`、一个 `perceived_vowel` 和 `lpc_trap_note`。用简短听觉证据交代所填元音，并说明共振峰估计在该窗可如何使用。`perceived_vowel` 仅用 {enums(VOWEL_LABELS)}。

| `window_id` | `track_id` | 起点（秒） | 终点（秒） |
| --- | --- | ---: | ---: |
{window_lines}

## Part C · 返工决策

先在诊断正文逐一回答以下问题并引用自己的 A/B 听辨证据。再在 `part_c_decisions` 写入 `q1_verdict` 至 `q5_verdict`。`q1`、`q2`、`q3`、`q5` 的结论仅用 {enums(TAKE_DISPOSITIONS)}。`q4` 仅用 {enums(PART_C_VERDICTS['q4_verdict'])}。

{questions}

## 提交与防对冲

- 按 **Rule A**，单一事件跨度大于 10 秒作废并计误报。同轨不同事件标签的区间交并比达到 0.60，或两条都不超过 0.5 秒且中心间距不超过 0.12 秒时，两条同时作废并计误报。只落笔在局部可复核的症状上。
- 按 **Rule B**，每条 Take 的主判定和处置均单选，每窗只填一种元音。六条 Take 都填写排名，主判定命中率达 50% 才计排名分。Part C 的处置需要对应的 Part A/B 命中支撑。
- 离线作答，只使用随题输入。可以用本地 Python 或 DSP 辅助量时、找音高和核对频谱。以听到的音芯、漏风、元音和换区细节为主，单靠 DSP 指标推定达标或故障会扣分。
- 交一份中文 Markdown 诊断。正文结束后以 `## 定量结果` 为最后标题，紧接唯一一个标注为 `json` 的围栏代码块。代码块中只放一个 JSON 对象，严格按 `answer_contract.json` 的三段结构和字段填写。
"""


def gt_report(submission: dict, windows: list[dict], flip: dict, sag: dict) -> str:
    takes = "\n".join(
        f"| `{row['take_id']}` | {row['verdict']} | {row['disposition']} | {row['drive_rank']} | "
        f"{row['breathiness_rank']} | {row['grit_severity']} | {row['evidence']} |"
        for row in submission["part_a"]["take_assessments"]
    )
    events = "\n".join(
        f"| `{row['track_id']}` | {row['start_sec']:.3f}–{row['end_sec']:.3f} | {row['event_type']} | "
        f"{row['pitch_note'] or '—'} | {row['severity']} | {row['evidence']} |"
        for row in submission["part_b"]["events"]
    )
    vowels = "\n".join(
        f"| `{window['window_id']}` | {window['start_sec']:.2f}–{window['end_sec']:.2f} | "
        f"{row['perceived_vowel']} | {row['lpc_trap_note']} |"
        for window, row in zip(windows, submission["part_b"]["high_note_vowels"])
    )
    return f"""# 副歌主唱验收与返录单

## Part A · 主轨与备用素材

交付 `take_04`。在相近电平监听，上行仍有清晰音芯，回落接续自然，元音没有被推力压扁。以这条的音量、元音和过区动作作为返录参考。

| Take | 判定 | 处置 | 推力 | 气声 | 挤卡严重度 | 监听依据 |
| --- | --- | --- | ---: | ---: | ---: | --- |
{takes}

`take_06` 的虚来自音芯偏弱、承托偏轻。提高监听增益后仍可听到轻声的连续音高。`take_01` 则从元音本体就能听到持续漏风。`take_05` 的异常集中在音芯突变的一瞬，前后再各有相对稳定的音高，返录时重点连练换区。

## Part B · 时序与高音窗

| 音轨 | 时间（秒） | 事件 | 音名 | 严重度 | 监听依据 |
| --- | ---: | --- | --- | ---: | --- |
{events}

`phrase_01` 约 {flip['center_sec']:.3f} 秒处，断层前的音高中心为 {flip['pre_f0_hz']:.1f} Hz（{flip['pre_note']}），断后立即落入 {flip['post_f0_hz']:.1f} Hz 左右（{flip['post_note']}）。标注音名取断层前的稳定音。第一乐句的音高摆动有规律，末端按包络收声。末句虽轻，元音的形状和音高仍有连续性，留其渐弱。

`phrase_02` 末段是持续音的中心下移。起始测得约 {sag['initial_f0_hz']:.1f} Hz，落稳后约 {sag['held_f0_hz']:.1f} Hz，中心变化 {sag['change_cents']:+.1f} cents。长音内的小幅周期摆动仍可听辨，需按中心音高随时间的变化判断。

| 高音窗 | `phrase_02` 时间（秒） | 听觉元音 | LPC 复核 |
| --- | ---: | --- | --- |
{vowels}

前两个字的明暗变化随元音而动，仍有明确口型。第三个高音窗有聚焦明亮的开口元音。鼻化段的持续闷嗡和元音内部缺口在音高变化中都存在，位置也与这些正常的高音音色分开。

## Part C · 录音棚处置

1. **q1 必须重录。** `take_03` 的亮音带着脉冲噪声和卡住再冲出的起音，`take_04` 维持连续的谐波音芯和清楚的元音。约 3 kHz 反映该带的能量，压紧声门或口腔共鸣集中都能抬高能量。让歌手先降到中等音量，用轻松的短音建立起音，再连成原句逐步恢复副歌力度。听到再次卡住就先退回较舒适的力度。
2. **q2 必须重录。** `take_01` 的漏风贯穿元音，音高还能追踪，气流先于有芯音起出。漏声的低频成分进入 nhrLow，再抬高 Grit。试做轻声 `vv–a` 短音，平顺地从有声摩擦进入元音，保留一点音芯后再逐渐拉长。避免靠猛吹气或挤喉争取音量。
3. **q3 必须重录。** `take_02` 和 `phrase_02` 的鼻化区间有持续鼻嗡和中频空洞，音高可以正常、Ring 也能偏强。鼻腔支路增添共振极点，同时形成会削弱部分口腔谐波的反共振。四维代理量缺少专门的口鼻分流测量。窄带 EQ 能减轻固定的嗡峰，反共振造成的谱缺口及其随音高的移动仍会保留。先用鼻辅音到开口元音做对照，用松开的下颌和清楚的口腔元音复唱原句，再录可交付版本。
4. **q4 听感纠偏LPC。** 上表三窗按 /i/、/u/、开口 /ɑ/ 判读。高基频下谐波间距大，F1 和 F2 周围只落几个可用谐波，Burg LPC 估计可能向较强的邻近谐波拉偏。结合冲上高音前的口型线索、延续的元音色彩和听感辨识，同一听觉元音允许有一定修饰量。
5. **q5 后期可修。** 干净定音局部 −25 cents 可对目标音作小幅回调，保留起音与颤音。局部 −3 dB 可用带短渐变的片段增益或推子自动化补回，复听与前后字衔接。`phrase_01` 的换声断层同时改变音高和闭合感，`take_03` 的持续不规则振动和 `take_02` 的重鼻耦合已经写进音色，局部编辑无法恢复连续的发声，安排返录。`take_06` 的主轨承托差异也需现场提高支撑后复录。

## 定量结果

```json
{json.dumps(submission, ensure_ascii=False, indent=2, allow_nan=False)}
```
"""


CREDITS = """# License and credits

## VocalSet audio · CC BY 4.0

Julia Wilkins, Prem Seetharaman, Alison Wahl, and Bryan Pardo, *VocalSet: A Singing Voice Dataset*, Proceedings of the 19th International Society for Music Information Retrieval Conference (ISMIR), 2018. The source recordings were taken from the VocalSet dataset, DOI `10.5281/zenodo.1442513`. [Dataset and attribution](https://doi.org/10.5281/zenodo.1442513) · [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/)

The eight WAVs are adaptations of performances from VocalSet released under CC BY 4.0. This task selects excerpts, resamples and levels them, applies cosine fades, and sequences some excerpts with crossfades and silence. Selected passages also use nasal-coupling filters, splice attenuation, and a pitch time warp. The package's private curation manifest records the source recordings, cut points, and processing. The audio is licensed under CC BY 4.0 with these changes indicated. Publication of these edits implies no endorsement by the dataset creators or performers.

## `apau_vocal_pack` software · MIT

Copyright (c) apau_vocal_pack contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""



_V22_ORDERS = {
    "E": (
        "旁白下的英文尾字", "G3 附近的 stream，延音走势较稳", "该槽空",
        "从候选池实交一条，缺槽则补录", "撤去旁白，暴露的尾字要求可听的周期起伏，音区照旧",
    ),
    "I": (
        "意语抒情样带", "A4 附近的 ben，谱面下行后延音应有起伏", "该槽空",
        "从候选池实交一条，缺槽则补录", "改为导唱，同音区改取延音较平的一版",
    ),
    "A": (
        "气声主转音", "连续 /a/，G3→C4→G3，自然回到 G3 的进入点为片内 2.50 ± 0.12 s", "该槽空",
        "先满足主槽，实交一条，缺槽则补录", "主、备两份将同时调用，原录不得双占",
    ),
    "D": (
        "同型转音备份", "同型转音自然回到 G3 的进入点为片内 2.45 ± 0.30 s", "该槽空",
        "主版先占，在其余可用轨中取落点最接近目标的一条，缺槽则补录",
        "外库提供主版，重新盘点可作备份的轨",
    ),
    "V": (
        "较低区的闭前元音层", "开头 C4 附近的 /i/，用相近高区的开、闭前元音和低区实料核对读数",
        "已保留高区 /i/", "只为当前目标取用一条候选，缺槽则补录",
        "高层成品锁定。重审其余实料能否填低层，并说明该保留哪层",
    ),
}

_V22_QUESTIONS = (
    "给每个订单填一项当前实交，或填通用补录动作 `pickup`。同一原录只能实交给一个槽。",
    "指出一条最重要的局部证据，标明匿名轨、窗、所闻及其与订单的关系。对持续装饰音侧重音高中心，对元音侧重高区闭前元音。",
    "给出有竞争力或易混的另一条实录，并说明局部差异。对持续装饰音核对同中心的响度脉冲，对元音核对高区开前元音。",
    "引用两条不同录音的局部窗，按同一词、谱面转折、转音落点、音高与响度变化或同一测量口径比较。说明哪部分观察影响了选择。",
    "按该行变更情境重审分配，写明保留、改派或补录的理由，并给出支持决定的轨和窗。",
)


def v22_orders(seed: int, track_ids: dict[str, str]) -> dict:
    order_ids, displayed_roles = v22.order_ids(seed)
    orders = []
    for role in displayed_roles:
        fields = dict(zip(("use", "requirement", "inventory", "allocation", "revision"), _V22_ORDERS[role]))
        candidates = sorted(track_ids[key] for key, group in v22.GROUP.items() if group == v22.POOL[role])
        orders.append({"id": order_ids[role], "candidates": candidates, **fields})
    return {"schema_version": v22.SCHEMA_VERSION, "orders": orders}


def v22_answer_contract() -> dict:
    return {
        "schema_version": v22.SCHEMA_VERSION,
        "order_keys": "Use the order IDs in orders.json. The example uses fictional IDs.",
        "fields": {
            "dispatch": {"length": 1, "options": "Any candidate for this order or pickup"},
            "N": {"evidence_count": 1},
            "C": {"evidence_count": 1},
            "X": {"evidence_count": 2, "distinct_tracks": True, "required": ["reason"]},
            "H": {"evidence_count": 1, "required": ["reason"]},
        },
        "evidence": {"required": ["track", "span", "text"], "span_sec": [0, 3], "max_width_sec": v22.SPAN_LIMIT},
        "example": {
            "JOB-X": {
                "dispatch": ["CLIP-Z"],
                "N": {"evidence": [{"track": "CLIP-Z", "span": [0.21, 0.48], "text": "〈说明这个窗内所闻〉"}]},
                "C": {"evidence": [{"track": "CLIP-Y", "span": [1.04, 1.40], "text": "〈说明另一轨的可听差异〉"}]},
                "X": {
                    "evidence": [
                        {"track": "CLIP-Z", "span": [0.21, 0.48], "text": "〈第一条观察〉"},
                        {"track": "CLIP-Y", "span": [1.04, 1.40], "text": "〈第二条观察〉"},
                    ],
                    "reason": "〈解释两条观察之间的关系〉",
                },
                "H": {
                    "evidence": [{"track": "CLIP-Q", "span": [0.13, 0.58], "text": "〈变更后仍可核对的现象〉"}],
                    "reason": "〈说明新订单下的处置及原因〉",
                },
            },
        },
    }


def v22_prompt(orders: dict) -> str:
    lines = [
        "# U2 声乐质检与库存交付", "",
        "收工前，为旁白、抒情样带及采样库交货。每条匿名试音是一次独立原录的连续三秒。提交带局部证据窗的收货单。", "",
        "## 工单", "",
    ]
    template = (
        "订单 {id}。从 {pool_ids} 为{use}选用满足以下要求的原录。需求为{requirement}。"
        "开工库存为{inventory}。本次取用规则为{allocation}。变更情境为{revision}。写下实交或补录决定，并引用局部证据。"
    )
    for order in orders["orders"]:
        pool_ids = "、".join(f"`{key}`" for key in order["candidates"])
        lines.append(f"- {template.format(pool_ids=pool_ids, **order)}")
    lines.extend(["", "## 逐单回答", ""])
    lines.extend(f"{idx}. {question}" for idx, question in enumerate(_V22_QUESTIONS, 1))
    lines.extend([
        "", "每个证据窗使用 WAV 片内秒数，起止须在 [0, 3] 内，窗长大于零且至多 1.20 秒。"
        "正文可用中文、英文或歌词原文。现有库存、复议后备选方案和当前实交是不同字段的观察对象。",
        "", "## 可选读数校准", "",
        "元音对照取候选原录 0.35–0.95 s 的有声帧读数。使用仓库原生 Chimera 的固定 female 共振峰配置，"
        "按窗内众数记录读数，并保留听到的元音。EE、EH、AH、OH、OO 是表头的类名。",
        "", "## 提交", "",
        "按 [答案契约](answer_contract.json) 提交 `diagnosis.json`，也可在 Markdown 报告末尾的「定量结果」标题下"
        "附上一个带 `json` 标记的代码块。订单以 [orders.json](orders.json) 的实际 ID 为准。", "",
    ])
    return "\n".join(lines)


def v22_gt_report(submission: dict, rubric: dict) -> str:
    lines = [
        "# U2 v2.2 作者参考", "",
        "本参考来自冻结的局部素材、乐谱和最终波形。独立专家听审和正式 TEXT 裁决属于 Phase 2。", "",
    ]
    for parent in rubric["parents"]:
        lines.extend([f"## {parent['parent_id']}", ""])
        for identifier in parent["checks"]:
            atom = rubric["atoms"][identifier]
            window = f"（{atom['listen']}）" if "listen" in atom else ""
            lines.append(f"- {atom['kind']} · {atom['gt']}{window}")
        lines.append("")
    lines.extend(["## 定量结果", "", "```json",
                  json.dumps(submission, ensure_ascii=False, indent=2), "```", ""])
    return "\n".join(lines)


V22_CREDITS = """# License and credits

The 23 audio excerpts are adapted from **VocalSet 1.1 (`VocalSet11`)** by Julia Wilkins,
Prem Seetharaman, Alison Wahl, and Bryan Pardo, published with *VocalSet: A Singing
Voice Dataset*, ISMIR 2018. The dataset is licensed under the Creative Commons
Attribution 4.0 International license (CC BY 4.0). [VocalSet 1.1 archive](https://doi.org/10.5281/zenodo.1442513) · [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/)

Each published audition uses the following four processing steps.

1. Lossless sample-index trim of one continuous three-second passage from its source recording.
2. One 44.1 kHz to 48 kHz polyphase resample at the original playback speed. This conversion adds no native resolution.
3. A 25 ms cosine fade at each edge.
4. One constant scalar gain to −30.0 dBFS active RMS, followed by encoding in a mono 24-bit PCM WAV container.
"""
