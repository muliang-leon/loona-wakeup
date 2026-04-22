"""双层判停（endpointing）。

输入：每帧 vad 概率 + 当前 ASR partial 文本。
输出：is_endpoint(bool, reason)

规则（对应 PRD 5/6 章）：
- 短静音 T_short(默认 600ms)：若句末"完整度"高 → 立即判停
- 长静音 T_long(默认 1500ms)：无论完整度，强制判停
- 完整度评分（轻量启发式，后期可换小模型）：
    末尾包含 ?/吗/呢/吧/。/啊/了 → +1
    末尾是 的/，/和/而且/然后/还有/就是 → -1
- 还在说话（vad>0.5）则重置静音计数
"""
from __future__ import annotations

import time
from dataclasses import dataclass


@dataclass
class EndpointConfig:
    short_silence_ms: int = 400
    long_silence_ms: int = 1100
    voice_threshold: float = 0.5
    min_speech_ms: int = 300        # 至少说过这么久才允许判停（防短噪声）


END_TAIL_POS = ("?", "？", "吗", "呢", "吧", "。", "啊", "了", "！", "!", ".",
                "啦", "哈", "谢", "击", "个", "上", "下", "起来")
END_TAIL_NEG = ("的", "，", ",", "和", "而且", "然后", "还有", "就是",
                "因为", "所以", "但是", "不过", "可是", "要不",
                "还", "再", "要", "该", "能", "会", "想", "去", "来",
                "为", "拿", "给", "从", "在", "跟", "和", "与", "帮",
                "让", "使", "把", "被", "一下", "一下子")


def completeness_score(text: str) -> int:
    if not text:
        return -1
    s = 0
    for w in END_TAIL_POS:
        if text.endswith(w):
            s += 1
            break
    for w in END_TAIL_NEG:
        if text.endswith(w):
            s -= 1
            break
    return s


class Endpointer:
    def __init__(self, cfg: EndpointConfig | None = None):
        self.cfg = cfg or EndpointConfig()
        self.reset()

    def reset(self) -> None:
        self._silence_ms: int = 0
        self._speech_ms: int = 0
        self._heard_voice: bool = False

    def update(self, vad_p: float, frame_ms: int, partial_text: str) -> tuple[bool, str]:
        c = self.cfg
        if vad_p >= c.voice_threshold:
            self._silence_ms = 0
            self._speech_ms += frame_ms
            self._heard_voice = True
            return False, ""

        # 还没听到任何语音 - 不算 endpoint
        if not self._heard_voice:
            return False, ""

        self._silence_ms += frame_ms

        if self._speech_ms < c.min_speech_ms:
            return False, ""

        if self._silence_ms >= c.long_silence_ms:
            return True, "long_silence"

        if self._silence_ms >= c.short_silence_ms:
            score = completeness_score(partial_text)
            if score > 0:
                return True, f"short_silence+complete({partial_text[-3:]!r})"

        return False, ""
