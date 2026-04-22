"""持续麦克风采集 + 环形缓冲 + 帧队列。

设计要点（避免卡死）：
- sounddevice 回调线程只做最轻的事：转 int16、推 ring buffer、推帧队列
- 不在回调线程跑任何 ONNX/识别推理（这会让回调超过 80ms 导致音频缓冲溢出）
- 上层从 frames_queue 拉帧到自己的 worker 线程处理
"""
from __future__ import annotations

import queue
import threading
from collections import deque
from typing import Optional

import numpy as np
import sounddevice as sd

from . import SAMPLE_RATE, FRAME_SAMPLES


class RingBuffer:
    def __init__(self, seconds: float = 2.5):
        self.capacity = int(seconds * SAMPLE_RATE)
        self._buf: deque[np.ndarray] = deque()
        self._size = 0
        self._lock = threading.Lock()

    def push(self, pcm: np.ndarray) -> None:
        with self._lock:
            self._buf.append(pcm)
            self._size += len(pcm)
            while self._buf and self._size - len(self._buf[0]) >= self.capacity:
                self._size -= len(self._buf.popleft())

    def snapshot_last(self, seconds: float) -> np.ndarray:
        n = min(self.capacity, int(seconds * SAMPLE_RATE))
        with self._lock:
            if not self._buf:
                return np.zeros(0, dtype=np.int16)
            data = np.concatenate(list(self._buf))
        return data[-n:] if len(data) > n else data


class AudioStream:
    """采集音频，把每帧塞到 frames_queue 与 ring buffer 中。"""

    def __init__(self, device: Optional[int] = None, ring_seconds: float = 6.0,
                 queue_max: int = 50, fixed_gain: float = 8.0):
        self.device = device
        self.ring = RingBuffer(seconds=ring_seconds)
        self.frames_queue: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=queue_max)
        self._stream: sd.InputStream | None = None
        self.dropped = 0   # 监控：被丢的帧数
        # 固定软件增益：补偿物理麦克风音量过低
        # 不会像 AGC 那样动态变化、不会扰乱 Silero VAD
        self.fixed_gain: float = fixed_gain
        # AGC：默认关闭，避免扭曲信号导致 VAD 失效
        self._agc_peak: float = 0.1
        self.enable_agc: bool = False

    def start(self) -> None:
        if self._stream is not None:
            return

        def _cb(indata, frames, time_info, status):
            x = indata[:, 0]
            # 固定增益预放大（线性）：物理麦音量太小时必备
            if self.fixed_gain != 1.0:
                x = np.clip(x * self.fixed_gain, -1.0, 1.0)
            if self.enable_agc:
                # 追踪近期驼峰（慢上升、快下降）
                cur_peak = float(np.max(np.abs(x))) if x.size > 0 else 0.0
                if cur_peak > self._agc_peak:
                    self._agc_peak = 0.7 * self._agc_peak + 0.3 * cur_peak
                else:
                    self._agc_peak = 0.99 * self._agc_peak + 0.01 * cur_peak
                self._agc_peak = max(0.05, self._agc_peak)
                # 只在有有意义信号时增益，最大 6x，避免静默被放大
                if cur_peak > 0.02:
                    gain = min(6.0, 0.6 / self._agc_peak)
                    x = np.clip(x * gain, -1.0, 1.0)
            pcm = (x * 32767).astype(np.int16)
            self.ring.push(pcm)
            try:
                self.frames_queue.put_nowait(pcm)
            except queue.Full:
                try:
                    self.frames_queue.get_nowait()
                    self.frames_queue.put_nowait(pcm)
                except Exception:
                    pass
                self.dropped += 1

        self._stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            blocksize=FRAME_SAMPLES,
            channels=1,
            dtype="float32",
            device=self.device,
            callback=_cb,
            latency="low",
        )
        self._stream.start()

    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        while not self.frames_queue.empty():
            try: self.frames_queue.get_nowait()
            except queue.Empty: break
