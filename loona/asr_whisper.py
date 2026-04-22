"""faster-whisper 后端：质量比 Vosk-small 好得多的离线中文 ASR。

接口与 StreamingASR 兼容（feed/partial/flush_final/reset），
但 Whisper 不擅长流式 partial，这里用"积累 PCM → flush 时整段识别"的方式。

第一次使用会自动从 HuggingFace 下载模型（small ~ 460MB），后续走本地缓存。
"""
from __future__ import annotations

import os
# 国内镜像加速 HuggingFace 下载（如未设置）
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from pathlib import Path
from typing import Optional
import threading

import numpy as np

try:
    from faster_whisper import WhisperModel
except ImportError as e:
    raise ImportError("请先安装 faster-whisper: pip install faster-whisper") from e


_MODEL_CACHE: dict[str, "WhisperModel"] = {}
_LOAD_LOCK = threading.Lock()


# 繁体→简体 转换器（懒加载）
_T2S_CONVERTER = None


def _to_simplified(text: str) -> str:
    """把繁体字符转为简体；若库不可用则原样返回。"""
    global _T2S_CONVERTER
    if not text:
        return text
    if _T2S_CONVERTER is None:
        try:
            from opencc import OpenCC
            _T2S_CONVERTER = OpenCC("t2s")
        except Exception:
            _T2S_CONVERTER = False  # 标记不可用
    if _T2S_CONVERTER and _T2S_CONVERTER is not False:
        try:
            return _T2S_CONVERTER.convert(text)
        except Exception:
            return text
    return text


import re


def _collapse_repeats(text: str) -> str:
    """折叠 Whisper 常见重复幻觉。

    可处理：
      - 整段重复：'我们要看看我们要看看我们要看看' → '我们要看看'
      - 空格分隔重复：'光的慢 光的慢 光的慢' → '光的慢'
      - 尾部重复：'你好啊跟法律跟法律跟法律跟法律' → '你好啊'
      - 逗号分隔重复：'好的，好的，好的' → '好的'
    """
    if not text:
        return text

    # 1) 空格分隔的相同 token 重复（如 '光的慢 光的慢 光的慢'）
    if " " in text:
        toks = [t for t in text.split() if t]
        if len(toks) >= 3:
            # 全部一样
            if len(set(toks)) == 1:
                return toks[0]
            # 周期性重复（如 ABC ABC ABC）
            for plen in range(1, len(toks) // 2 + 1):
                period = toks[:plen]
                if all(toks[i:i + plen] == period
                       for i in range(0, len(toks) - plen + 1, plen)) \
                       and len(toks) // plen >= 2:
                    return " ".join(period)

    n = len(text)

    # 2) 整段是 seg 重复（前缀模式）
    for L in range(2, max(3, n // 2) + 1):
        seg = text[:L]
        repeats = n // L
        if repeats >= 2 and text.startswith(seg * repeats) and (n - L * repeats) <= 2:
            return seg

    # 3) 尾部重复：去掉末尾连续重复的 n-gram，保留主干
    #    检测最末 L 字符是否在尾部连续出现 ≥3 次，若是，截断保留首次之前的内容
    for L in range(2, min(8, n // 3) + 1):
        tail = text[-L:]
        # 计算从末尾起，tail 连续出现多少次
        cnt = 0
        i = n
        while i >= L and text[i - L:i] == tail:
            cnt += 1
            i -= L
        if cnt >= 3:
            # 保留首次出现位置之前的内容（含第一次 tail 本身）
            head = text[:i + L]
            if head and head != text:
                return head.rstrip()

    # 4) 逗号分隔重复
    if "," in text or "，" in text:
        parts = [p.strip() for p in text.replace("，", ",").split(",") if p.strip()]
        if len(parts) >= 3 and len(set(parts)) <= max(1, len(parts) // 3):
            seen = []
            for p in parts:
                if p not in seen:
                    seen.append(p)
            return "，".join(seen).rstrip("，,")

    return text.rstrip("，, ")


_LEADING_DIGITS_RE = re.compile(r"^\s*(?:\d{1,2}\s+){2,5}(?=[\u4e00-\u9fff])")


# 中文数字 → 阿拉伯数字映射
_CN_DIGIT_MAP = {
    "零": 0, "〇": 0, "○": 0,
    "一": 1, "壹": 1, "幺": 1,
    "二": 2, "贰": 2, "两": 2,
    "三": 3, "叁": 3,
    "四": 4, "肆": 4,
    "五": 5, "伍": 5,
    "六": 6, "陆": 6,
    "七": 7, "柒": 7,
    "八": 8, "捌": 8,
    "九": 9, "玖": 9,
}
_CN_UNIT = {"十": 10, "百": 100, "千": 1000, "万": 10000, "亿": 100000000}
_CN_NUM_CHARS = set(_CN_DIGIT_MAP.keys()) | set(_CN_UNIT.keys())
# 匹配连续中文数字串（≥2 字，避免误转单个"一""二"语气词）
_CN_NUM_RE = re.compile(r"[零〇○一壹幺二贰两三叁四肆五伍六陆七柒八捌九玖十百千万亿]{2,}")


def _cn_to_arabic(s: str) -> str:
    """把一段连续中文数字转为阿拉伯数字字符串。

    支持两种模式：
      - 串数字（手机号/编号）：纯数字字符无单位 → 直接逐位转  '一三八' → '138'
      - 量数字（带单位）："三十五" → 35, "两千零二十四" → 2024
    其他情况保持原文。
    """
    if not s:
        return s
    has_unit = any(ch in _CN_UNIT for ch in s)
    if not has_unit:
        # 全是数字字符 → 逐位
        out = []
        for ch in s:
            if ch in _CN_DIGIT_MAP:
                out.append(str(_CN_DIGIT_MAP[ch]))
            else:
                return s  # 含未知字符，放弃转换
        return "".join(out)
    # 带单位的量词：用累加器解析
    try:
        total = 0
        section = 0      # 万/亿以内的小节
        current = 0      # 当前数字
        for ch in s:
            if ch in _CN_DIGIT_MAP:
                current = _CN_DIGIT_MAP[ch]
            elif ch == "十":
                section += (current if current else 1) * 10
                current = 0
            elif ch == "百":
                section += current * 100
                current = 0
            elif ch == "千":
                section += current * 1000
                current = 0
            elif ch == "万":
                section = (section + current) * 10000
                total += section
                section = 0
                current = 0
            elif ch == "亿":
                total = (total + section + current) * 100000000
                section = 0
                current = 0
            else:
                return s
        total += section + current
        return str(total) if total > 0 else s
    except Exception:
        return s


def _normalize_cn_numbers(text: str) -> str:
    """把文本中所有连续中文数字串替换成阿拉伯数字。"""
    if not text:
        return text
    return _CN_NUM_RE.sub(lambda m: _cn_to_arabic(m.group(0)), text)


def _strip_leading_loose_digits(text: str) -> str:
    """剥离开头空格分隔的孤立数字幻听。

    例：
        "2 3 刚刚你没有听到" → "刚刚你没有听到"
        "1 3 6 我的手机号"   → "我的手机号"
    仅在数字后紧跟中文字时剥离，避免误伤"3 个苹果""2024 年"等正常表述。
    """
    if not text:
        return text
    m = _LEADING_DIGITS_RE.match(text)
    if m:
        return text[m.end():].lstrip()
    return text


def _get_model(name: str = "small", compute_type: str = "int8") -> "WhisperModel":
    """加载并缓存模型。compute_type=int8 在 CPU 上速度可接受、内存小。"""
    key = f"{name}|{compute_type}"
    with _LOAD_LOCK:
        if key not in _MODEL_CACHE:
            _MODEL_CACHE[key] = WhisperModel(
                name, device="cpu", compute_type=compute_type
            )
        return _MODEL_CACHE[key]


class WhisperASR:
    """与 StreamingASR 行为兼容的 Whisper 包装。

    - feed(pcm): 累积 int16 PCM
    - partial(): 返回最近一次 flush 的文本（Whisper 不真流式）
    - flush_final(): 对累积音频做识别，返回中文文本
    """

    def __init__(self, model_name: str = "small", language: str = "zh"):
        self.model = _get_model(model_name)
        self.language = language
        self._buf = bytearray()
        self._last_text: str = ""

    def reset(self) -> None:
        self._buf = bytearray()
        self._last_text = ""

    def feed(self, pcm_int16: np.ndarray):
        self._buf += pcm_int16.tobytes()
        return None

    def partial(self) -> str:
        # Whisper 没有真正的流式 partial；返回上次 flush 的结果
        return self._last_text

    def flush_final(self) -> str:
        if len(self._buf) < 16000 * 2 * 0.3:  # 少于 0.3 秒不识别
            self._buf = bytearray()
            return ""
        pcm = np.frombuffer(bytes(self._buf), dtype=np.int16).astype(np.float32) / 32768.0
        self._buf = bytearray()

        # ---- 录音能量护栏：整段过弱直接跳过 ASR，避免幻听 + 节省 ~1s ----
        if pcm.size > 0:
            rms_global = float(np.sqrt(np.mean(pcm * pcm)))
            peak_global = float(np.max(np.abs(pcm)))
            # 经验阈值：经过 8× 增益后真正人声 rms ≥ 0.02 / peak ≥ 0.1
            if rms_global < 0.008 or peak_global < 0.05:
                self._last_text = ""
                return ""

        # ---- 音频预处理 ----
        # 1) DC 去偏：消除直流分量（电源/采集卡偏置）
        if pcm.size > 0:
            pcm = pcm - float(np.mean(pcm))
        # 2) 强制峰值归一化到 0.7（不论原始大小），让 Whisper 在统一动态范围识别
        peak = float(np.max(np.abs(pcm))) if pcm.size > 0 else 0.0
        if peak > 1e-4:
            target = 0.7
            gain = target / peak
            # 限制最大增益，避免放大底噪后产生幻听
            gain = min(gain, 20.0)
            pcm = np.clip(pcm * gain, -1.0, 1.0)

        try:
            segments, _info = self.model.transcribe(
                pcm,
                language=self.language,
                beam_size=2,                       # 速度/准确折中（5→2，约快 2x）
                best_of=1,
                vad_filter=False,                  # 关闭：外层 endpointer 已切好，避免 Whisper VAD 把整段当静音丢掉
                condition_on_previous_text=False,
                temperature=0.0,                   # 关掉回退采样，省时间
                compression_ratio_threshold=2.4,
                log_prob_threshold=-1.0,
                no_speech_threshold=0.5,
                without_timestamps=True,           # 不要时间戳，更快

            )
            # 收集 + 段级置信度过滤（Whisper 偶尔吐出幻听段）
            kept: list[str] = []
            for seg in segments:
                seg_text = (seg.text or "").strip()
                if not seg_text:
                    continue
                # 段级 no_speech / logprob 兜底
                if getattr(seg, "no_speech_prob", 0.0) > 0.7:
                    continue
                if getattr(seg, "avg_logprob", 0.0) < -1.2:
                    continue
                kept.append(seg_text)
            text = "".join(kept).strip()
            # 过滤幻听：单字符重复 / 同一短语重复
            # 注意：不再丢弃多位纯数字（如 "12345""2024"），只过滤 ≤1 位的孤立数字
            if text:
                if len(text) <= 1 and text.isdigit():
                    text = ""          # 孤立"0""1"多为幻听
                elif len(set(text)) == 1 and len(text) >= 2:
                    text = ""          # "嗯nnn""00000"连同字符
                else:
                    text = _collapse_repeats(text)
                    # 清洗开头空格分隔的孤立数字幻听（如 "2 3 刚刚..." → "刚刚..."）
                    # 仅当后面紧跟中文/英文字时才剥离
                    text = _strip_leading_loose_digits(text)
                    # 中文数字 → 阿拉伯数字（"一二三"→"123"，"两千零二十四"→"2024"）
                    text = _normalize_cn_numbers(text)
                    # 繁体 → 简体（Whisper small 中文模型偏向繁体输出）
                    text = _to_simplified(text)
        except Exception:
            text = ""
        self._last_text = text
        return text
