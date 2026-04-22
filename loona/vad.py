"""Silero VAD 包装（v3 接口：input/sr/h/c → output/hn/cn，h/c shape=(2,1,64)）。

复用 openWakeWord 已下载的 silero_vad.onnx，节省一次下载。
输入任意长度 PCM int16，按 480/512/1024 子帧推理（这里 512=32ms 标准帧）。
返回最后一个子帧的语音概率。
"""
from __future__ import annotations

import os
from pathlib import Path
import numpy as np

try:
    import onnxruntime as ort
except ImportError as e:
    raise ImportError("请先安装 onnxruntime: pip install onnxruntime") from e


def _default_model_path() -> Path:
    import openwakeword
    return Path(openwakeword.__file__).parent / "resources" / "models" / "silero_vad.onnx"


class SileroVAD:
    FRAME_SIZE = 512  # @ 16k = 32ms（silero v3 推荐）

    def __init__(self, model_path: Path | None = None, sample_rate: int = 16000):
        path = Path(model_path) if model_path else _default_model_path()
        if not path.exists():
            raise FileNotFoundError(f"silero_vad.onnx not found at {path}")
        # 限制线程数避免和音频争 CPU
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 3  # 屏蔽 W 级日志
        self.session = ort.InferenceSession(str(path),
                                             sess_options=opts,
                                             providers=["CPUExecutionProvider"])
        self.sample_rate = sample_rate
        self._h = np.zeros((2, 1, 64), dtype=np.float32)
        self._c = np.zeros((2, 1, 64), dtype=np.float32)
        self._sr = np.array(sample_rate, dtype=np.int64)

    def reset(self) -> None:
        self._h.fill(0.0)
        self._c.fill(0.0)

    def process_chunk(self, pcm_int16: np.ndarray) -> float:
        x = pcm_int16.astype(np.float32) / 32768.0
        last_p = 0.0
        for i in range(0, len(x), self.FRAME_SIZE):
            chunk = x[i:i + self.FRAME_SIZE]
            if len(chunk) < self.FRAME_SIZE:
                chunk = np.pad(chunk, (0, self.FRAME_SIZE - len(chunk)))
            inputs = {
                "input": chunk[None, :].astype(np.float32),
                "sr": self._sr,
                "h": self._h,
                "c": self._c,
            }
            out, hn, cn = self.session.run(["output", "hn", "cn"], inputs)
            self._h = hn
            self._c = cn
            last_p = float(out[0][0])
        return last_p
