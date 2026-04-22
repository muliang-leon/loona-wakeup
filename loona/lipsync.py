"""口型 - 声音同步校验。

目标：判断当前麦克风里的人声是不是镜头里这个人发出的。
- 输入: 嘴部运动序列 (~30Hz, from CameraTracker) + 音频能量序列 (~12.5Hz, from VAD/RMS)
- 输出: lip_sync ∈ [0,1]，越高越同步

实现：
- 共同时间网格上重采样（10Hz/100ms 桶）
- 对最近 ~1.5s 窗口里两序列做 Pearson 相关
- 同时给"双方都活跃"加权（避免静默互相为 0 也算同步）
"""
from __future__ import annotations

import math
import threading
import time
from collections import deque
from typing import Deque, Tuple


_BUCKET_SEC = 0.1     # 100ms 一个时间桶
_WINDOW_SEC = 1.5     # 关注最近 1.5s
_MIN_BUCKETS = 8      # 至少 8 个桶才计算


class LipSyncCorrelator:
    def __init__(self):
        self._lock = threading.Lock()
        # 桶 = (bucket_index, sum, count)
        self._mouth: Deque[Tuple[int, float, int]] = deque()
        self._audio: Deque[Tuple[int, float, int]] = deque()
        self._score: float = 0.0

    @staticmethod
    def _bucket_of(t: float) -> int:
        return int(t / _BUCKET_SEC)

    def _push(self, dq: Deque[Tuple[int, float, int]], ts: float, val: float):
        bi = self._bucket_of(ts)
        if dq and dq[-1][0] == bi:
            i, s, c = dq[-1]
            dq[-1] = (i, s + val, c + 1)
        else:
            dq.append((bi, val, 1))
        # 保留最近 ~3s 桶
        cutoff = bi - int(3.0 / _BUCKET_SEC)
        while dq and dq[0][0] < cutoff:
            dq.popleft()

    # ---- 输入端 ----
    def push_mouth(self, ts: float, mouth_motion: float):
        with self._lock:
            self._push(self._mouth, ts, float(mouth_motion))

    def push_audio(self, ts: float, energy: float):
        """energy 任意非负标量；推荐用 VAD 概率或归一化 RMS"""
        with self._lock:
            self._push(self._audio, ts, float(energy))

    # ---- 输出 ----
    def compute(self, now: float | None = None) -> float:
        if now is None:
            now = time.time()
        with self._lock:
            cur = self._bucket_of(now)
            start = cur - int(_WINDOW_SEC / _BUCKET_SEC)

            def to_map(dq):
                m = {}
                for i, s, c in dq:
                    if i >= start and i <= cur and c > 0:
                        m[i] = s / c
                return m

            ma = to_map(self._mouth)
            aa = to_map(self._audio)

        # 公共桶
        common = sorted(set(ma.keys()) & set(aa.keys()))
        if len(common) < _MIN_BUCKETS:
            return self._decay()

        xs = [ma[i] for i in common]
        ys = [aa[i] for i in common]
        n = len(xs)
        mx = sum(xs) / n
        my = sum(ys) / n
        sxy = sum((xs[i] - mx) * (ys[i] - my) for i in range(n))
        sx = math.sqrt(sum((v - mx) ** 2 for v in xs))
        sy = math.sqrt(sum((v - my) ** 2 for v in ys))
        if sx < 1e-6 or sy < 1e-6:
            # 一边平直，无相关性
            r = 0.0
        else:
            r = sxy / (sx * sy)
        # 把 [-1,1] 映射到 [0,1]，并对负相关（反相）压低
        r01 = max(0.0, r)  # 反相直接判 0
        # 双方都活跃才有意义
        active = min(mx, my)
        # active 的归一系数：当两者均值 > 0.05 视为充分活跃
        gate = max(0.0, min(1.0, active / 0.05))
        score = r01 * gate
        # 平滑
        self._score = 0.7 * self._score + 0.3 * float(score)
        return self._score

    def _decay(self) -> float:
        self._score *= 0.9
        return self._score

    def reset(self):
        with self._lock:
            self._mouth.clear()
            self._audio.clear()
            self._score = 0.0
