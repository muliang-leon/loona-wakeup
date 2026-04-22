"""KWS（Keyword Spotting）包装：复用 openWakeWord，仅作为意图融合的一路信号。

不再像 v1 那样作为唯一触发源，命中只是 boost intent_score。
"""
from __future__ import annotations

from typing import Iterable
import numpy as np

try:
    from openwakeword.model import Model
except Exception:
    Model = None


class KWS:
    def __init__(self, models: Iterable[str] = ("alexa", "hey_mycroft", "hey_rhasspy")):
        if Model is None:
            self.model = None
            return
        self.model = Model(wakeword_models=list(models), inference_framework="onnx")
        self.last_scores: dict[str, float] = {}
        # 滑动平均：平滑多帧避免偶发高分误触发
        self._smooth = 0.0

    def process_chunk(self, pcm_int16: np.ndarray) -> float:
        """返回所有唤醒词中最高分的滑动平均。"""
        if self.model is None:
            return 0.0
        try:
            scores = self.model.predict(pcm_int16)
        except Exception:
            return 0.0
        self.last_scores = {k: float(v) for k, v in scores.items()}
        cur = max(self.last_scores.values()) if self.last_scores else 0.0
        # 平滑：0.5*上次 + 0.5*当前，减少“闪点”误触发
        self._smooth = 0.5 * self._smooth + 0.5 * cur
        return self._smooth
