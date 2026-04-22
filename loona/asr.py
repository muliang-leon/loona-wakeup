"""流式 Vosk ASR 包装。

- 增量喂 PCM，随时取 partial / final 结果
- 上层在判停后 flush 拿最终文本
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import re

try:
    from vosk import Model, KaldiRecognizer, SetLogLevel
    SetLogLevel(-1)
except ImportError as e:
    raise ImportError("请先安装 vosk: pip install vosk") from e

from . import SAMPLE_RATE


# Vosk-small 中文模型常见误识别修正表
_ASR_FIX = {
    "鲁那": "loona", "路那": "loona", "卢娜": "loona", "露娜": "loona",
    "五迪": "loona", "路拿": "loona",
}


def _post_process(text: str) -> str:
    """ASR 文本后处理：去赘、修正常见误识别、合并重复字。"""
    if not text:
        return ""
    s = text.replace(" ", "")
    # 修正常见误识别
    for wrong, right in _ASR_FIX.items():
        s = s.replace(wrong, right)
    # 合并连续 3+ 个相同字为 2 个（“嗯嗯嗯嗯”→“嗯嗯”）
    s = re.sub(r"(.)\1{2,}", r"\1\1", s)
    return s.strip()


class StreamingASR:
    def __init__(self, model_dir: Path):
        self.model = Model(str(model_dir))
        self._rec: Optional[KaldiRecognizer] = None
        self._buffered_final: str = ""   # 累计 Vosk 内部自动分段识别出的文本
        self.reset()

    def reset(self) -> None:
        # 不加语法约束（自由识别），加语法会限制可识别词集；
        # Vosk small 模型对自由口语识别更友好。
        self._rec = KaldiRecognizer(self.model, SAMPLE_RATE)
        self._rec.SetWords(False)
        # 让 Vosk 也尝试给出多候选（可用 SetMaxAlternatives，但 partial 接口不支持）
        try:
            self._rec.SetMaxAlternatives(0)
        except Exception:
            pass
        self._buffered_final = ""

    def feed(self, pcm_int16: np.ndarray) -> Optional[str]:
        """喂入音频；如果触发了一次内部 final（vosk 自己也会切句），返回 final 文本，否则 None。"""
        if self._rec is None:
            self.reset()
        if self._rec.AcceptWaveform(pcm_int16.tobytes()):
            r = json.loads(self._rec.Result())
            text = _post_process(r.get("text") or "")
            if text:
                self._buffered_final += text
            return text or None
        return None

    def partial(self) -> str:
        """返回 已识别的完整句子 + 当前 partial。"""
        if self._rec is None:
            return self._buffered_final
        try:
            r = json.loads(self._rec.PartialResult())
            cur = _post_process(r.get("partial") or "")
        except Exception:
            cur = ""
        return self._buffered_final + cur

    def flush_final(self) -> str:
        """判停后调用，拿当前轮的最终文本，并重置识别器。"""
        if self._rec is None:
            return self._buffered_final
        try:
            r = json.loads(self._rec.FinalResult())
            tail = _post_process(r.get("text") or "")
        except Exception:
            tail = ""
        text = self._buffered_final + tail
        self.reset()
        return text
