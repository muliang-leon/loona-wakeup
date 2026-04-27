"""基于 MFCC + DTW 的个人化 'Loona' 唤醒词检测。

无需大模型。用户录 3-5 段"露娜"短样本作模板,
后续音频流式对每个 "voice burst" (~0.4-1.2s) 计算 MFCC,
与每个模板做 DTW, 若最小距离 < 阈值即命中。
"""
from __future__ import annotations

import wave
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from scipy.signal import lfilter

SAMPLE_RATE = 16000
FRAME_LEN = 400        # 25ms @ 16k
FRAME_HOP = 160        # 10ms
N_MEL = 26
N_MFCC = 13
PRE_EMPHASIS = 0.97

TEMPLATE_DIR = Path(__file__).resolve().parent.parent / "samples" / "wakeword"


def _hz_to_mel(f: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + f / 700.0)


def _mel_to_hz(m: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def _mel_filterbank(n_mel: int, n_fft: int, sr: int) -> np.ndarray:
    low_mel = _hz_to_mel(np.array([0.0]))
    high_mel = _hz_to_mel(np.array([sr / 2.0]))
    mels = np.linspace(low_mel[0], high_mel[0], n_mel + 2)
    hz = _mel_to_hz(mels)
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    fb = np.zeros((n_mel, n_fft // 2 + 1), dtype=np.float32)
    for i in range(1, n_mel + 1):
        l, c, r = bins[i - 1], bins[i], bins[i + 1]
        if c > l:
            fb[i - 1, l:c] = (np.arange(l, c) - l) / (c - l)
        if r > c:
            fb[i - 1, c:r] = (r - np.arange(c, r)) / (r - c)
    return fb


_FFT_SIZE = 512
_MEL_FB = _mel_filterbank(N_MEL, _FFT_SIZE, SAMPLE_RATE)
_DCT = np.array(
    [[np.cos(np.pi * k * (2 * n + 1) / (2 * N_MEL))
      for n in range(N_MEL)] for k in range(N_MFCC)],
    dtype=np.float32,
)


def mfcc(pcm_int16: np.ndarray) -> np.ndarray:
    """返回 (n_frames, N_MFCC*3) MFCC + Δ + ΔΔ, 列归一化。"""
    if len(pcm_int16) < FRAME_LEN:
        return np.zeros((0, N_MFCC * 3), dtype=np.float32)
    x = pcm_int16.astype(np.float32) / 32768.0
    # pre-emphasis
    x = lfilter([1.0, -PRE_EMPHASIS], [1.0], x).astype(np.float32)
    # 分帧
    n_frames = 1 + (len(x) - FRAME_LEN) // FRAME_HOP
    if n_frames <= 2:
        return np.zeros((0, N_MFCC * 3), dtype=np.float32)
    idx = np.arange(FRAME_LEN)[None, :] + (FRAME_HOP * np.arange(n_frames))[:, None]
    frames = x[idx] * np.hamming(FRAME_LEN).astype(np.float32)
    # FFT
    spec = np.abs(np.fft.rfft(frames, n=_FFT_SIZE)).astype(np.float32) ** 2
    # mel
    mel = spec @ _MEL_FB.T
    mel = np.log(mel + 1e-8)
    # DCT
    feat = mel @ _DCT.T
    # Δ (中心差分)
    pad = np.pad(feat, ((1, 1), (0, 0)), mode="edge")
    delta = (pad[2:] - pad[:-2]) / 2.0
    pad2 = np.pad(delta, ((1, 1), (0, 0)), mode="edge")
    delta2 = (pad2[2:] - pad2[:-2]) / 2.0
    full = np.concatenate([feat, delta, delta2], axis=1)
    # CMN
    full -= full.mean(axis=0, keepdims=True)
    s = full.std(axis=0, keepdims=True)
    full /= (s + 1e-6)
    return full.astype(np.float32)


def dtw_distance(a: np.ndarray, b: np.ndarray) -> float:
    """O(N*M) 朴素 DTW. 返回归一化距离 (除以路径长度)。"""
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return float("inf")
    inf = np.float32(1e9)
    cost = np.full((n + 1, m + 1), inf, dtype=np.float32)
    cost[0, 0] = 0.0
    for i in range(1, n + 1):
        ai = a[i - 1]
        for j in range(max(1, i - n // 2 - 5), min(m + 1, i + m // 2 + 5)):
            d = float(np.sum((ai - b[j - 1]) ** 2))
            cost[i, j] = d + min(cost[i - 1, j], cost[i, j - 1], cost[i - 1, j - 1])
    return float(cost[n, m] / (n + m))


# 模板质量门
MIN_TEMPLATE_RMS = 0.05        # 整段最大能量低于此, 视为没说话
ABS_VOICE_RMS = 0.025          # 语音帧绝对能量门
MIN_TEMPLATE_FRAMES = 30       # 主峰段最少 30 帧 (=300ms)
MAX_TEMPLATE_FRAMES = 65       # 最多 65 帧 (=650ms), "露娜" 实际长度
MAX_BURSTS = 2                 # 主能量峰 ≤ 2 (双音节最多两峰)


def _smooth(x: np.ndarray, w: int = 5) -> np.ndarray:
    if len(x) < w:
        return x
    k = np.ones(w, dtype=np.float32) / w
    return np.convolve(x, k, mode="same")


def _count_bursts(rms: np.ndarray, th: float) -> int:
    """统计 RMS 超过阈值的连通段数(中间允许 ≤3 帧低谷)。"""
    s = _smooth(rms, 3)
    above = s > th
    n = 0
    i = 0
    L = len(above)
    while i < L:
        if above[i]:
            n += 1
            j = i
            while j < L:
                if above[j]:
                    j += 1
                else:
                    # 允许短谷
                    k = j
                    while k < L and not above[k] and (k - j) < 4:
                        k += 1
                    if k < L and above[k]:
                        j = k
                    else:
                        break
            i = j
        else:
            i += 1
    return n


def _trim_voice(pcm: np.ndarray) -> Tuple[np.ndarray, int]:
    """中心化裁剪: 找主能量段(平滑后的峰), 左右扩到能量降至 30% 峰值。"""
    rms = _frame_rms(pcm)
    if rms.size == 0:
        return pcm[:0], 0
    s = _smooth(rms, 5)
    peak = float(s.max())
    if peak < ABS_VOICE_RMS:
        return pcm[:0], 0
    c = int(np.argmax(s))
    th = max(ABS_VOICE_RMS, peak * 0.30)
    # 向左扩
    i0 = c
    quiet = 0
    while i0 > 0:
        if s[i0 - 1] > th:
            i0 -= 1
            quiet = 0
        else:
            quiet += 1
            if quiet > 5:
                break
            i0 -= 1
    # 向右扩
    i1 = c
    quiet = 0
    while i1 < len(s) - 1:
        if s[i1 + 1] > th:
            i1 += 1
            quiet = 0
        else:
            quiet += 1
            if quiet > 5:
                break
            i1 += 1
    # 限长
    n_frames = i1 - i0 + 1
    if n_frames > MAX_TEMPLATE_FRAMES:
        half = MAX_TEMPLATE_FRAMES // 2
        i0 = max(0, c - half)
        i1 = min(len(s) - 1, c + half)
        n_frames = i1 - i0 + 1
    pcm_out = pcm[i0 * FRAME_HOP : (i1 + 1) * FRAME_HOP + FRAME_LEN]
    return pcm_out, n_frames


def template_quality(pcm: np.ndarray) -> Tuple[bool, str, int]:
    """评估录音是否合格。返回 (ok, 原因, 有效帧)。"""
    if pcm.size == 0:
        return False, "空音频", 0
    rms = _frame_rms(pcm)
    peak = float(rms.max())
    if peak < MIN_TEMPLATE_RMS:
        return False, f"音量过低(峰值={peak:.3f},需≥{MIN_TEMPLATE_RMS}); 请贴近麦克风", 0
    n_bursts = _count_bursts(rms, peak * 0.30)
    if n_bursts > MAX_BURSTS:
        return False, f"检测到{n_bursts}个能量包(应≤{MAX_BURSTS}); 请只清晰说一遍'露娜'两字", 0
    trimmed, nf = _trim_voice(pcm)
    if nf < MIN_TEMPLATE_FRAMES:
        return False, f"主能量段过短({nf}帧,需≥{MIN_TEMPLATE_FRAMES}=300ms); 请完整说出'露-娜'两字", nf
    if nf > MAX_TEMPLATE_FRAMES:
        return False, f"主能量段过长({nf}帧,需≤{MAX_TEMPLATE_FRAMES}=600ms); 请说快一点", nf
    return True, "OK", nf


def load_templates() -> List[np.ndarray]:
    """读取 samples/wakeword/*.wav 计算 MFCC 模板, 仅保留质量合格的。"""
    feats: List[np.ndarray] = []
    if not TEMPLATE_DIR.exists():
        return feats
    for p in sorted(TEMPLATE_DIR.glob("*.wav")):
        with wave.open(str(p), "rb") as wf:
            sr = wf.getframerate()
            pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
        if sr != SAMPLE_RATE:
            continue
        ok, _reason, _nf = template_quality(pcm)
        if not ok:
            continue
        trimmed, _ = _trim_voice(pcm)
        f = mfcc(trimmed)
        if len(f) >= MIN_TEMPLATE_FRAMES:
            feats.append(f)
    return feats


def _frame_rms(pcm: np.ndarray) -> np.ndarray:
    n_frames = max(1, 1 + (len(pcm) - FRAME_LEN) // FRAME_HOP)
    out = np.zeros(n_frames, dtype=np.float32)
    for i in range(n_frames):
        s = i * FRAME_HOP
        seg = pcm[s : s + FRAME_LEN].astype(np.float32) / 32768.0
        out[i] = float(np.sqrt(np.mean(seg ** 2) + 1e-12))
    return out


class LoonaWakeWord:
    """流式: 维护 1.5s 滑动 PCM 窗口, 检测到 voice burst 后 DTW 匹配模板。"""

    def __init__(self, threshold: Optional[float] = None, gain: float = 4.0):
        self.templates = load_templates()
        self.gain = gain
        self.threshold = threshold if threshold is not None else self._auto_threshold()
        self._buf = np.zeros(0, dtype=np.int16)
        self._max_buf = SAMPLE_RATE * 2  # 2s
        self._cooldown_samples = 0

    def _auto_threshold(self) -> float:
        """阈值 = 模板间 DTW 中位距 × 0.85 (经验: 同词内匹配 < 模板互距)。"""
        if len(self.templates) < 2:
            return 25.0
        dists = []
        for i, a in enumerate(self.templates):
            for b in self.templates[i + 1:]:
                dists.append(dtw_distance(a, b))
        if not dists:
            return 25.0
        med = float(np.median(dists))
        return float(np.clip(med * 0.85, 12.0, 35.0))

    @property
    def n_templates(self) -> int:
        return len(self.templates)

    def reload_templates(self) -> int:
        self.templates = load_templates()
        self.threshold = self._auto_threshold()
        return len(self.templates)

    def process_chunk(self, pcm_int16: np.ndarray) -> Tuple[bool, float]:
        """返回 (命中, 最佳距离)。"""
        if not self.templates:
            return False, float("inf")
        if self._cooldown_samples > 0:
            self._cooldown_samples = max(0, self._cooldown_samples - len(pcm_int16))
            self._buf = np.zeros(0, dtype=np.int16)
            return False, float("inf")

        # gain 后追加
        amp = np.clip(pcm_int16.astype(np.float32) * self.gain, -32768, 32767).astype(np.int16)
        self._buf = np.concatenate([self._buf, amp])[-self._max_buf:]
        if len(self._buf) < int(SAMPLE_RATE * 0.4):
            return False, float("inf")

        # 全 buf RMS
        rms_full = _frame_rms(self._buf)
        s_full = _smooth(rms_full, 5)
        peak = float(s_full.max())
        if peak < ABS_VOICE_RMS:
            return False, float("inf")

        # 中心化裁剪
        seg, nf = _trim_voice(self._buf)
        if nf < MIN_TEMPLATE_FRAMES or nf > MAX_TEMPLATE_FRAMES:
            return False, float("inf")

        # ---- 紧致性检查: 全 buf 中"语音活动帧"应≥85%落在裁剪段内 ----
        th_voice = max(ABS_VOICE_RMS, peak * 0.30)
        active = s_full > th_voice
        n_active = int(active.sum())
        if n_active == 0:
            return False, float("inf")
        # 找裁剪段在 s_full 中的对应位置 (用 _trim_voice 同逻辑重算)
        c = int(np.argmax(s_full))
        i0 = c
        quiet = 0
        while i0 > 0:
            if s_full[i0 - 1] > th_voice:
                i0 -= 1
                quiet = 0
            else:
                quiet += 1
                if quiet > 5:
                    break
                i0 -= 1
        i1 = c
        quiet = 0
        while i1 < len(s_full) - 1:
            if s_full[i1 + 1] > th_voice:
                i1 += 1
                quiet = 0
            else:
                quiet += 1
                if quiet > 5:
                    break
                i1 += 1
        n_inside = int(active[i0:i1 + 1].sum())
        if n_inside < n_active * 0.85:
            # 长句中段, 拒绝
            return False, float("inf")

        # 主峰必须新鲜 (距 buf 末尾 ≤ 0.5s)
        if (len(rms_full) - 1 - i1) * FRAME_HOP > int(0.5 * SAMPLE_RATE):
            return False, float("inf")

        feat = mfcc(seg)
        if len(feat) < MIN_TEMPLATE_FRAMES:
            return False, float("inf")
        dists = [dtw_distance(feat, t) for t in self.templates]
        best = min(dists)
        if best < self.threshold:
            self._cooldown_samples = SAMPLE_RATE * 1
            self._buf = np.zeros(0, dtype=np.int16)
            return True, best
        return False, best
