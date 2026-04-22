"""SenseVoice (sherpa-onnx) ASR 后端：中文识别准确率显著优于 Whisper-small。

接口与 StreamingASR/WhisperASR 兼容（feed/partial/flush_final/reset）。
SenseVoice 是非流式离线模型：一段音频 → 一次解码，CPU int8 单句 ~150-300ms。

模型路径：models/sense-voice/  目录下需有：
  - model.int8.onnx
  - tokens.txt
"""
from __future__ import annotations

from pathlib import Path
import threading
import re

import numpy as np

try:
    import sherpa_onnx
except ImportError as e:
    raise ImportError("请先安装 sherpa-onnx: pip install sherpa-onnx") from e


_MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "sense-voice"
_RECOGNIZER = None
_LOCK = threading.Lock()


# SenseVoice 的输出会带 "<|zh|><|NEUTRAL|><|Speech|><|woitn|>..." 样式 tag
_TAG_RE = re.compile(r"<\|[^|]*\|>")


# 沿用 whisper 后端的简体转换 + 重复折叠
_T2S_CONVERTER = None


def _to_simplified(text: str) -> str:
    global _T2S_CONVERTER
    if not text:
        return text
    if _T2S_CONVERTER is None:
        try:
            from opencc import OpenCC
            _T2S_CONVERTER = OpenCC("t2s")
        except Exception:
            _T2S_CONVERTER = False
    if _T2S_CONVERTER and _T2S_CONVERTER is not False:
        try:
            return _T2S_CONVERTER.convert(text)
        except Exception:
            return text
    return text


def _collapse_repeats(text: str) -> str:
    if not text:
        return text
    if " " in text:
        toks = [t for t in text.split() if t]
        if len(toks) >= 3:
            if len(set(toks)) == 1:
                return toks[0]
            for plen in range(1, len(toks) // 2 + 1):
                period = toks[:plen]
                if all(toks[i:i + plen] == period
                       for i in range(0, len(toks) - plen + 1, plen)) \
                       and len(toks) // plen >= 2:
                    return " ".join(period)
    n = len(text)
    for L in range(2, max(3, n // 2) + 1):
        seg = text[:L]
        repeats = n // L
        if repeats >= 2 and text.startswith(seg * repeats) and (n - L * repeats) <= 2:
            return seg
    for L in range(2, min(8, n // 3) + 1):
        tail = text[-L:]
        cnt = 0
        i = n
        while i >= L and text[i - L:i] == tail:
            cnt += 1
            i -= L
        if cnt >= 3:
            head = text[:i + L]
            if head and head != text:
                return head.rstrip()
    return text.rstrip("，, ")


def _get_recognizer():
    global _RECOGNIZER
    with _LOCK:
        if _RECOGNIZER is not None:
            return _RECOGNIZER
        model_path = _MODEL_DIR / "model.int8.onnx"
        tokens_path = _MODEL_DIR / "tokens.txt"
        if not model_path.exists() or not tokens_path.exists():
            raise FileNotFoundError(
                f"SenseVoice 模型文件缺失：{model_path}\n"
                f"请下载 sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17 到 {_MODEL_DIR}"
            )
        _RECOGNIZER = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(model_path),
            tokens=str(tokens_path),
            num_threads=4,
            use_itn=True,           # 反规范化：'一二三' → '123'，自动加标点
            language="zh",          # 强制中文（避免误判英文）
            debug=False,
        )
        return _RECOGNIZER


class SenseVoiceASR:
    """与 WhisperASR 行为兼容的 SenseVoice 包装。"""

    def __init__(self):
        self.recognizer = _get_recognizer()
        self._buf = bytearray()
        self._last_text: str = ""

    def reset(self) -> None:
        self._buf = bytearray()
        self._last_text = ""

    def feed(self, pcm_int16: np.ndarray):
        self._buf += pcm_int16.tobytes()
        return None

    def partial(self) -> str:
        return self._last_text

    def flush_final(self) -> str:
        # 至少 0.3s 音频才识别
        if len(self._buf) < 16000 * 2 * 0.3:
            self._buf = bytearray()
            return ""
        pcm = np.frombuffer(bytes(self._buf), dtype=np.int16).astype(np.float32) / 32768.0
        self._buf = bytearray()

        # 能量护栏：整段过弱直接跳过
        if pcm.size > 0:
            rms_global = float(np.sqrt(np.mean(pcm * pcm)))
            peak_global = float(np.max(np.abs(pcm)))
            if rms_global < 0.008 or peak_global < 0.05:
                self._last_text = ""
                return ""

        # DC 去偏 + 峰值归一
        if pcm.size > 0:
            pcm = pcm - float(np.mean(pcm))
        peak = float(np.max(np.abs(pcm))) if pcm.size > 0 else 0.0
        if peak > 1e-4:
            gain = min(0.7 / peak, 20.0)
            pcm = np.clip(pcm * gain, -1.0, 1.0)

        try:
            stream = self.recognizer.create_stream()
            stream.accept_waveform(16000, pcm)
            self.recognizer.decode_stream(stream)
            raw = stream.result.text or ""
        except Exception as e:
            self._last_text = ""
            return ""

        # 清洗：剥离 SenseVoice 的 emotion/event tag
        text = _TAG_RE.sub("", raw).strip()
        # 去掉前后空格 & 折叠空格
        text = re.sub(r"\s+", " ", text).strip()

        if text:
            if len(text) <= 1 and text.isdigit():
                text = ""
            elif len(set(text)) == 1 and len(text) >= 2:
                text = ""
            else:
                text = _collapse_repeats(text)
                text = _to_simplified(text)

        self._last_text = text
        return text
