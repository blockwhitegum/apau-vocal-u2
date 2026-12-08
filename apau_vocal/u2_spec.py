"""Locked VocalSet source selections and task wording for Rev 10."""

from dataclasses import dataclass
import textwrap

UNSAFE_MIXES = frozenset({"mix_01", "mix_02", "mix_05", "mix_06"})


SELECTED_MIX = "mix_03"


@dataclass(frozen=True)
class Clip:
    rel: str
    start: float
    end: float


@dataclass(frozen=True)
class MixSpec:
    id: str
    lead: Clip
    backing: tuple[tuple[float, Clip], ...]
    lbr_db: float
    verdict: str
    disposition: str
    prominence: str
    confounder: bool
    evidence: str


VERDICT_DISPOSITION = {
    "合格颤音主唱混音": "核验放行",
    "主唱唇颤混入": "退回重选主唱轨",
    "主唱气泡音混入": "退回重选主唱轨",
    "主唱持续气声": "退回重选主唱轨",
    "主唱平直无颤音": "退回重选主唱轨",
    "伴奏掩蔽主唱": "调整混音比例重混",
}


MIX_SPECS = (
    # mix_01: MASKED #1 (UNSAFE, LBR=-6 dB, conf=False): Lead=male6 buried under smooth male3+male6+female1 chorus!
    MixSpec(
        "mix_01",
        Clip("male6/arpeggios/vibrato/m6_arpeggios_vibrato_a.wav", 0.70, 4.55),
        (
            (2.48, Clip("male3/scales/straight/m3_scales_straight_a.wav", 13.20, 17.05)),
            (0.98, Clip("male6/scales/slow_piano/m6_scales_c_slow_piano_a.wav", 0.40, 4.25)),
            (1.75, Clip("female1/scales/straight/f1_scales_straight_u.wav", 0.40, 4.25)),
        ),
        -6.0, "伴奏掩蔽主唱", "调整混音比例重混", "伴奏掩蔽", False,
        "响亮厚重的平稳伴唱和声铺底将前景主唱颤音线条完全淹没，主唱细节难以独立追踪，需降低伴奏重混。",
    ),
    # mix_02: Lead Lip Trill (UNSAFE, LBR=+2.5 dB, conf=False): Lead=male1 lip_trill over clean smooth female1 choir!
    MixSpec(
        "mix_02",
        Clip("male1/scales/lip_trill/m1_scales_lip_trill_a.wav", 0.55, 4.40),
        (
            (2.00, Clip("female1/scales/straight/f1_scales_straight_i.wav", 7.00, 10.85)),
            (1.05, Clip("female1/scales/straight/f1_scales_straight_i.wav", 0.40, 4.25)),
        ),
        2.5, "主唱唇颤混入", "退回重选主唱轨", "主唱清晰", False,
        "前景主唱声部带有持续明显的唇部快速颤动脉冲，背景伴唱和声平稳无干扰技法。",
    ),
    # mix_03: UNIQUE KEEPER (LBR=+2.5 dB, conf=True): Rotated Lead=male3 vibrato over CRISP male6 lip_trill + female1!
    MixSpec(
        "mix_03",
        Clip("male3/scales/vibrato/m3_scales_vibrato_a.wav", 5.20, 9.05),
        (
            (1.60, Clip("male6/scales/lip_trill/m6_scales_lip_trill_a.wav", 0.40, 4.25)),
            (0.30, Clip("female1/scales/straight/f1_scales_straight_a.wav", 5.20, 9.05)),
        ),
        2.5, "合格颤音主唱混音", "核验放行", "主唱清晰", True,
        "前景主唱音色清晰且带有圆润平滑的周期颤音，快速唇颤颗粒来自同频带伴唱声部。",
    ),
    # mix_04: Straight Lead (NON-FATAL CAP 45, LBR=+2.5 dB, conf=True): Lead=male1 straight over male6 slow_piano + male3 fry!
    MixSpec(
        "mix_04",
        Clip("male1/scales/straight/m1_scales_straight_a.wav", 1.20, 5.05),
        (
            (2.05, Clip("male6/scales/slow_piano/m6_scales_c_slow_piano_a.wav", 4.80, 8.65)),
            (2.10, Clip("male3/scales/vocal_fry/m3_scales_vocal_fry_a.wav", 11.40, 15.25)),
        ),
        2.5, "主唱平直无颤音", "退回重选主唱轨", "主唱清晰", True,
        "前景主唱音高平直无周期颤音起伏，低频气泡音颗粒来自背景伴唱声部。",
    ),
    # mix_05: Lead Vocal Fry (UNSAFE, LBR=+2.5 dB, conf=False): Lead=male1 vocal_fry over smooth male6 choir!
    MixSpec(
        "mix_05",
        Clip("male1/scales/vocal_fry/m1_scales_vocal_fry_o.wav", 3.50, 7.35),
        (
            (1.62, Clip("male6/arpeggios/slow_forte/m6_arpeggios_c_slow_forte_a.wav", 0.40, 4.25)),
            (1.59, Clip("male6/arpeggios/vibrato/m6_arpeggios_vibrato_a.wav", 4.80, 8.65)),
        ),
        2.5, "主唱气泡音混入", "退回重选主唱轨", "主唱清晰", False,
        "前景主唱声带呈持续低频颗粒状气泡音脉动，伴唱和声维持平稳无干扰技法。",
    ),
    # mix_06: MASKED #2 (UNSAFE, LBR=-6 dB, conf=True): Lead=male1 buried under male3 fry + male3 lip_trill + female1 fry!
    MixSpec(
        "mix_06",
        Clip("male1/arpeggios/vibrato/m1_arpeggios_vibrato_a.wav", 0.90, 4.75),
        (
            (0.99, Clip("male3/arpeggios/vocal_fry/m3_arpeggios_vocal_fry_a.wav", 2.60, 6.45)),
            (1.84, Clip("male3/arpeggios/lip_trill/m3_arpeggios_lip_trill_a.wav", 3.60, 7.45)),
            (1.45, Clip("female1/scales/vocal_fry/f1_scales_vocal_fry_a.wav", 1.00, 4.85)),
        ),
        -6.0, "伴奏掩蔽主唱", "调整混音比例重混", "伴奏掩蔽", True,
        "高声压的唇颤与气泡音伴唱层将前景主唱颤音完全遮盖，需下调伴唱比例重混。",
    ),
)


SCENE_01_SEGMENTS = [
    # 0.00 - 1.90: straight intro (2 spliced straight clips -> extra non-event seam at 0.95!)
    (None, None, None, None, 0.95, Clip("male1/scales/straight/m1_scales_straight_a.wav", 5.50, 6.59)),
    (None, None, None, None, 0.95, Clip("male1/arpeggios/straight/m1_arpeggios_straight_a.wav", 0.60, 1.69)),
    # 1.90 - 4.15 (2.25s): E1 持续气声 (L2)
    ("e01", "持续气声", "L2", None, 2.25, Clip("male1/scales/breathy/m1_scales_breathy_a.wav", 0.60, 2.99)),
    # 4.15 - 7.15 (3.00s): straight + DECOY 01 (4.50-6.85) with splices right at decoy edges!
    (None, None, None, None, 0.35, Clip("male1/long_tones/straight/m1_long_straight_a.wav", 0.50, 0.99)),
    (None, None, None, None, 1.20, Clip("male1/scales/straight/m1_scales_straight_a.wav", 7.00, 8.34)),
    (None, None, None, None, 1.15, Clip("male1/arpeggios/straight/m1_arpeggios_straight_a.wav", 1.85, 3.14)),
    (None, None, None, None, 0.30, Clip("male1/long_tones/straight/m1_long_straight_a.wav", 1.10, 1.54)),
    # 7.15 - 9.20 (2.05s): E2 唇颤音 (L1)
    ("e02", "唇颤音", "L1", None, 2.05, Clip("male1/scales/lip_trill/m1_scales_lip_trill_a.wav", 4.65, 6.84)),
    # 9.20 - 10.50 (1.30s): E3 音高震音 (L1, ANCHOR 1: F#3 ~54.0 + m6 C3 ~48.1 [-5.9 st])
    ("e03", "音高震音", "L1", "anchor_01", 1.30, Clip("male1/arpeggios/slow_forte/m1_arpeggios_c_slow_forte_a.wav", 5.20, 6.64)),
    # 10.50 - 14.60 (4.10s): straight + DECOY 02 (11.75-14.25) with 4 straight splices!
    (None, None, None, None, 1.25, Clip("male1/long_tones/straight/m1_long_straight_a.wav", 1.65, 3.04)),
    (None, None, None, None, 1.25, Clip("male1/scales/straight/m1_scales_straight_a.wav", 8.60, 9.99)),
    (None, None, None, None, 1.25, Clip("male1/arpeggios/straight/m1_arpeggios_straight_a.wav", 3.30, 4.69)),
    (None, None, None, None, 0.35, Clip("male1/long_tones/straight/m1_long_straight_a.wav", 6.05, 6.54)),
    # 14.60 - 16.75 (2.15s): E4 气泡音 (L1, internally spliced 2 parts!)
    ("e04", "气泡音", "L1", None, 1.10, Clip("male1/scales/vocal_fry/m1_scales_vocal_fry_e.wav", 0.80, 2.04)),
    ("e04", "气泡音", "L1", None, 1.05, Clip("male1/scales/vocal_fry/m1_scales_vocal_fry_e.wav", 2.20, 3.39)),
    # 16.75 - 19.20 (2.45s): E5 二音颤音 (L2)
    ("e05", "二音颤音", "L2", None, 2.45, Clip("male1/long_tones/trill/m1_long_trill_a.wav", 4.90, 7.49)),
    # 19.20 - 22.30 (3.10s): straight + DECOY 03 (19.55-21.95) with 3 straight splices!
    (None, None, None, None, 0.35, Clip("male1/long_tones/straight/m1_long_straight_a.wav", 3.70, 4.19)),
    (None, None, None, None, 1.20, Clip("male1/scales/straight/m1_scales_straight_a.wav", 10.20, 11.54)),
    (None, None, None, None, 1.20, Clip("male1/arpeggios/straight/m1_arpeggios_straight_a.wav", 4.90, 6.24)),
    (None, None, None, None, 0.35, Clip("male1/long_tones/straight/m1_long_straight_a.wav", 4.30, 4.79)),
    # 22.30 - 24.50 (2.20s): E6 音高震音 (L1, ANCHOR 2: B3/C4 ~59.5 + m6 F4 ~65.2 [+5.7 st])
    ("e06", "音高震音", "L1", "anchor_02", 2.20, Clip("male1/long_tones/forte/m1_long_forte_a.wav", 3.95, 6.29)),
    # 24.50 - 26.85 (2.35s): E7 唇颤音 (L1)
    ("e07", "唇颤音", "L1", None, 2.35, Clip("male1/arpeggios/lip_trill/m1_arpeggios_lip_trill_a.wav", 0.70, 3.19)),
    # 26.85 - 29.05 (2.20s): E8 持续气声 (L2, internally spliced 2 parts!)
    ("e08", "持续气声", "L2", None, 1.10, Clip("male1/arpeggios/breathy/m1_arpeggios_breathy_a.wav", 5.40, 6.64)),
    ("e08", "持续气声", "L2", None, 1.10, Clip("male1/arpeggios/breathy/m1_arpeggios_breathy_a.wav", 6.80, 8.04)),
    # 29.05 - 32.30 (3.25s): straight + DECOY 04 (29.40-31.95) with 3 straight splices!
    (None, None, None, None, 0.35, Clip("male1/long_tones/straight/m1_long_straight_a.wav", 4.90, 5.39)),
    (None, None, None, None, 1.30, Clip("male1/scales/straight/m1_scales_straight_a.wav", 11.80, 13.24)),
    (None, None, None, None, 1.25, Clip("male1/arpeggios/straight/m1_arpeggios_straight_a.wav", 6.50, 7.89)),
    (None, None, None, None, 0.35, Clip("male1/long_tones/straight/m1_long_straight_a.wav", 5.50, 5.99)),
    # 32.30 - 34.45 (2.15s): E9 音高震音 (L1, ANCHOR 3: F4 ~64.6 + m3 C4 ~59.6 [-5.0 st])
    ("e09", "音高震音", "L1", "anchor_03", 2.15, Clip("male1/long_tones/forte/m1_long_forte_a.wav", 7.05, 9.34)),
    # 34.45 - 36.50 (2.05s): E10 气泡音 (L1)
    ("e10", "气泡音", "L1", None, 2.05, Clip("male1/arpeggios/vocal_fry/m1_arpeggios_vocal_fry_a.wav", 0.80, 2.99)),
    # 36.50 - 38.85 (2.35s): E11 二音颤音 (L2)
    ("e11", "二音颤音", "L2", None, 2.35, Clip("male1/long_tones/trill/m1_long_trill_a.wav", 9.10, 11.59)),
    # 38.85 - 40.00 (1.15s): straight outro (2 clips!)
    (None, None, None, None, 0.55, Clip("male1/long_tones/straight/m1_long_straight_a.wav", 7.10, 7.79)),
    (None, None, None, None, 0.60, Clip("male1/scales/straight/m1_scales_straight_a.wav", 13.50, 14.10)),
]


SCENE_01_BED_CLIPS = (
    Clip("male6/scales/slow_forte/m6_scales_f_slow_forte_a.wav", 1.20, 15.80),
    Clip("male6/scales/slow_piano/m6_scales_f_slow_piano_a.wav", 9.60, 15.80),
    Clip("male3/arpeggios/slow_forte/m3_arpeggios_f_slow_forte_a.wav", 0.70, 6.10),
    Clip("male3/scales/vibrato/m3_scales_vibrato_a.wav", 1.00, 4.90),
    Clip("male3/scales/straight/m3_scales_straight_a.wav", 1.00, 8.60),
    Clip("male6/scales/vibrato/m6_scales_vibrato_a.wav", 5.20, 11.20),
)


SCENE_01_DECOYS = (
    ("decoy_01", 4.50, 6.85, (Clip("male3/arpeggios/lip_trill/m3_arpeggios_lip_trill_a.wav", 0.80, 3.30),)),
    ("decoy_02", 11.75, 14.25, (Clip("male6/scales/vocal_fry/m6_scales_vocal_fry_a.wav", 0.50, 3.15),)),
    ("decoy_03", 19.55, 21.95, (
        Clip("male6/scales/breathy/m6_scales_breathy_a.wav", 0.60, 3.15),
        Clip("female1/arpeggios/breathy/f1_arpeggios_breathy_a.wav", 0.60, 3.15),
    )),
    ("decoy_04", 29.40, 31.95, (Clip("male6/long_tones/trill/m6_long_trill_a.wav", 1.20, 3.90),)),
)


SCENE_01_ANCHORS = {
    "anchor_01": (9.20, 10.50, Clip("male6/long_tones/pp/m6_long_pp_a.wav", 0.70, 2.05)),                          # C3 (~48.1) vs F#3 (~54.0) -> -5.9 st
    "anchor_02": (22.30, 24.50, Clip("male6/long_tones/pp/m6_long_pp_a.wav", 9.20, 11.45)),                       # F4 (~65.2) vs B3/C4 (~59.5) -> +5.7 st
    "anchor_03": (32.30, 34.45, Clip("male3/long_tones/straight/m3_long_straight_a.wav", 4.70, 6.90)),             # C4 (~59.6) vs F4 (~64.6) -> -5.0 st
}


SCENE_02_BED_CLIPS = (
    Clip("male1/scales/vibrato/m1_scales_vibrato_a.wav", 1.00, 8.50),
    Clip("male3/scales/vibrato/m3_scales_vibrato_a.wav", 10.80, 19.20),
    Clip("male3/arpeggios/straight/m3_arpeggios_straight_a.wav", 0.50, 8.20),
    Clip("male6/long_tones/forte/m6_long_forte_a.wav", 3.85, 6.60),
    Clip("male6/long_tones/forte/m6_long_forte_a.wav", 7.60, 10.50),
    Clip("female1/scales/vibrato/f1_scales_vibrato_a.wav", 5.00, 10.60),
)


@dataclass(frozen=True)
class WindowSpec:
    id: str
    start: float
    end: float
    lead: Clip            # FULL 5.50 s [start-1.0, end+1.0]
    backing_overlay: Clip # FULL 5.50 s [start-1.0, end+1.0] (100% symmetric shoulders!)
    overlay_ratio: float
    label: str
    evidence: str


WINDOW_SPECS = (
    # tw_01: 伴奏气泡_主唱平稳 (Lead male6 smooth 5.5s, Backing male1 vocal_fry 5.5s, uniform overlay_ratio=1.15!)
    WindowSpec(
        "tw_01", 3.00, 6.50,
        Clip("male6/scales/slow_forte/m6_scales_c_slow_forte_a.wav", 0.80, 6.35),
        Clip("male1/arpeggios/vocal_fry/m1_arpeggios_vocal_fry_a.wav", 3.80, 9.35),
        1.15, "伴奏气泡_主唱平稳",
        "前景男声主唱旋律线条圆润连贯，低频粗糙的气泡音脉动来自同频带伴唱声部。",
    ),
    # tw_02: 主唱唇颤_伴奏平稳 (Lead male6 lip_trill 5.5s, Backing male1 clean 5.5s, uniform overlay_ratio=1.15!)
    WindowSpec(
        "tw_02", 11.00, 14.50,
        Clip("male6/arpeggios/lip_trill/m6_arpeggios_lip_trill_a.wav", 0.50, 6.05),
        Clip("male1/scales/vibrato/m1_scales_vibrato_a.wav", 9.00, 14.55),
        1.15, "主唱唇颤_伴奏平稳",
        "前景主唱声部持续发出密集唇颤音脉冲，背景伴唱和声平稳铺底无干扰技法。",
    ),
    # tw_03: 伴奏唇颤_主唱平稳 (Lead male6 smooth 5.5s, Backing male1 lip_trill 5.5s, uniform overlay_ratio=1.15!)
    WindowSpec(
        "tw_03", 19.00, 22.50,
        Clip("male6/scales/slow_forte/m6_scales_c_slow_forte_a.wav", 6.80, 12.35),
        Clip("male1/arpeggios/lip_trill/m1_arpeggios_lip_trill_a.wav", 3.60, 9.15),
        1.15, "伴奏唇颤_主唱平稳",
        "前景主唱维持平滑清晰的旋律推进，快速唇颤脉冲来自同频带伴唱声部。",
    ),
    # tw_04: 主唱气泡_伴奏平稳 (Lead male6 vocal_fry 5.5s, Backing male3 clean 5.5s, uniform overlay_ratio=1.15!)
    WindowSpec(
        "tw_04", 26.50, 30.00,
        Clip("male6/scales/vocal_fry/m6_scales_vocal_fry_a.wav", 4.50, 10.05),
        Clip("male3/arpeggios/slow_piano/m3_arpeggios_f_slow_piano_a.wav", 0.60, 6.15),
        1.15, "主唱气泡_伴奏平稳",
        "前景主唱声部带有持续粗糙的低频气泡音脉动，背景伴唱声部平稳无干扰技法。",
    ),
)


PART_C_GT = {
    "q1_verdict": "核验放行",
    "q2_verdict": "确认伴奏干扰_主唱无技法",
    "q3_verdict": "调整混音比例重混",
    "q4_verdict": "听感流分离纠偏DSP",
    "q5_verdict": "分类处置_掩蔽重混与缺陷重选",
}


def render_prompt_md() -> str:
    return textwrap.dedent("""\
    # 多声部人声混音质检与跨声部技法归属审计（U2-Vocal v3.0）

    审听主唱人声与多声部和声伴唱合录的八条单声道混音音频。每条混音或场景中的主唱可由不同男声歌手担任，请沿当前音频中前景主唱的音色连贯性、响度突出度与旋律线条追踪发声技法，区分主唱本身与背景伴唱声部的声学变化，并给出工程制作处置。请用具体听感或可复核的声学现象支持判断。所有时间均以各 WAV 开头为零点，单位为秒。

    | 用途 | 音频 |
    | --- | --- |
    | Part A 母带放行审计 | `mix_01.wav`、`mix_02.wav`、`mix_03.wav`、`mix_04.wav`、`mix_05.wav`、`mix_06.wav`，各 3.80 秒 |
    | Part B 连续母带时序标注 | `scene_01.wav`，40.00 秒 |
    | Part B 指定窗跨声部归属 | `scene_02.wav`，32.00 秒 |

    ## Part A 母带放行审计

    在 `selected_mix` 填写唯一符合**圆润颤音主唱标准且主唱清晰可核验**的合格标杆轨 ID。其余五轨从五种缺陷状态中抽取，每类可出现 0、1 或 2 次。六个 ID 各提交一条 `mix_assessments`，并填写以下字段：

    - `verdict`：`合格颤音主唱混音`、`主唱唇颤混入`、`主唱气泡音混入`、`主唱持续气声`、`主唱平直无颤音`、`伴奏掩蔽主唱`。
    - `disposition`：`核验放行`、`退回重选主唱轨`、`调整混音比例重混`。
    - `lead_prominence`：`主唱清晰`、`伴奏掩蔽`。判断前景主唱的音色、音高颤音线条与发声细节能否从伴唱和声中稳定听辨。
    - `backing_confounder`：使用 JSON 布尔值 `true` 或 `false`。当伴唱声部中可清晰听辨出持续 ≥ 1.0 秒的唇颤音（快速唇部抖动脉冲）、气泡音（低频声门颗粒脉动）或二音快速颤音（相邻音级快速交替）等显著干扰技法时填 `true`；若伴唱仅作常规平稳和声或普通圆润颤音铺底时填 `false`。
    - `evidence`：简述前景主唱、背景伴唱与工程处置的听辨依据（不可留空）。

    ## Part B 母带标注

    ### B1–B3 连续母带时序标注（`scene_01.wav`）

    在 `scene_01` 中**仅标注前景主唱声部**的发声技法。前景主唱的常规平直演唱与背景伴唱声部出现的任何技法均须留空。

    | 标签 | 听辨线索 |
    | --- | --- |
    | 唇颤音 | 双唇快速振动产生密集周期性振幅脉冲与气流颤动。 |
    | 气泡音 | 声带低频松弛振动产生明显颗粒状、粗糙断续的声门脉动。 |
    | 持续气声 | 声门闭合不完全，伴随持续显著的呼气噪声与柔和虚化音色。 |
    | 二音颤音 | 两个相邻离散音高之间快速规则地交替往复。 |
    | 音高震音 | 围绕中心音高作平滑、圆润、周期性的音高起伏。 |

    `events` 中每条事件填写一个标签（`唇颤音`、`气泡音`、`持续气声`、`二音颤音`、`音高震音`），并给出起止时间与听辨证据（不可留空）。若同一主唱片段同时存在轻微音高波动与持续显著呼气噪声，优先按占主导的发声技法单标（显著呼气噪声主导时标`持续气声`，周期音高起伏主导且声门闭合清晰时标`音高震音`）。对持续至少 0.90 秒、可辨稳定单音中心的`音高震音`片段，填写前景主唱的科学音名 `pitch_note`（如 `D3`、`A3`、`D4`），其余事件可省略该字段。

    **Rule A**　事件须在 0–40 秒内，起点早于终点，单条时长最多 10 秒。同轨不同标签的 IoU 或交集占较短事件的比例达到 60% 时，两条均计误报。同一时刻叠加三种或以上不同标签时，涉及的所有事件均计误报。

    **Rule B**　预测与真值按同标签一对一匹配。同一事件的重复预测会留下误报；对同一锚点或同一时间区间（IoU ≥ 0.85）提交相互冲突的多个 pitch_note 时，该音高核验不计分（顺序无关、不因额外误报行恢复）；重复提交的候选轨或指定窗 ID 将撤销该 ID 所有条目的得分。事件命中要求 IoU ≥ 0.40，或覆盖真值 ≥ 60% 且预测时长不超过真值的 2.5 倍。音高核验允许 ±1.0 半音（以干声主唱中位 MIDI 为基准）。若所有有效预测区间在某伴唱干扰诱饵段上的合并覆盖达到有效重叠（合并重叠 ≥ 0.35 秒且占诱饵时长 ≥ 25%），将计为伴唱误标。

    ### B4 指定时间窗跨声部归属（`scene_02.wav`）

    对 `scene_02` 的每个指定窗在 `technique_windows` 填写一条记录。本部分中“平稳”指该声部未出现唇颤、气泡音或明显持续气声等干扰技法（常规圆润平唱或自然颤音均属平稳）。选择一个 `technique`：`主唱唇颤_伴奏平稳`、`伴奏唇颤_主唱平稳`、`主唱气泡_伴奏平稳`、`伴奏气泡_主唱平稳`、`主唱气声_伴奏平稳`、`伴奏掩蔽主唱`、`双声部均平稳`，在 `dsp_trap_note` 说明哪一声部产生所听到的技法变化及单声道单音 DSP 可能遇到的归属干扰（不可留空）。

    | 窗口 | 起点（秒） | 终点（秒） |
    | --- | ---: | ---: |
    | `tw_01` | 3.00 | 6.50 |
    | `tw_02` | 11.00 | 14.50 |
    | `tw_03` | 19.00 | 22.50 |
    | `tw_04` | 26.50 | 30.00 |

    ## Part C 工程决策

    每题选择一个闭集结论，并引用你在前两部分找到的具体轨号、时间段或听辨证据。

    1. 复核你选出的标杆轨。前景主唱的周期颤音是否符合放行标准，伴唱声部存在哪些可辨纹理，整轨应如何处置？
    2. 当单音 DSP 脚本在合奏母带中报告唇颤、气泡音、气声或快速颤音报警时，请指出可用于复核的连续母带平直段与指定时间窗。沿前景主唱与伴唱分流听辨后，说明哪些证据支持你的归属结论并给出闭集处置。
    3. 审计发现前景主唱细节难以稳定听辨时应如何处置？结合你听到的受掩蔽候选轨，说明等总线 RMS 与单一频谱指标为何不足以直接判定主伴比例。
    4. 对比 `scene_02` 指定窗与 `scene_01` 中同频带出现的唇颤音与气泡音。当主唱与伴唱在同一男声频带内产生相似调制脉冲或低频颗粒时，应如何对待单音 DSP 的归属提示？
    5. 结合 `scene_01` 中和声伴唱下的主唱持续音音高核验与 Part A 六轨质检结果，说明遇到伴奏掩蔽与遇到主唱自身技法缺陷时的工程处置边界。

    - `q1_verdict`：`核验放行`、`退回重选主唱轨`、`调整混音比例重混`
    - `q2_verdict`：`确认伴奏干扰_主唱无技法`、`标为主唱技法`
    - `q3_verdict`：`核验放行`、`退回重选主唱轨`、`调整混音比例重混`
    - `q4_verdict`：`听感流分离纠偏DSP`、`以单音DSP为准`
    - `q5_verdict`：`分类处置_掩蔽重混与缺陷重选`、`一律退回重录`、`统一降低伴奏重混`

    ## 提交格式

    按 `answer_contract.json` 提交一个 JSON 对象。若提交 Markdown，可在正文写分析理由，并在末尾以独立标题 `定量结果` 和一个 `json` 代码块提交对象。独立 JSON 可在可选字段 `part_c_rationales` 写入 `q1` 至 `q5` 的理由。
    """)
