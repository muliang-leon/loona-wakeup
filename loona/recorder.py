"""样例录制器: 把 N 秒钟的 (音频 + 每帧信号) 落盘, 用于离线调阈值。

输出:
    samples/{label}/{timestamp}.wav        # 16kHz mono int16
    samples/{label}/{timestamp}.jsonl      # 每帧一行: {ts, vad, face, mouth}
"""
from __future__ import annotations

import json
import time
import wave
from pathlib import Path
from threading import Lock
from typing import List, Tuple

import numpy as np

from . import SAMPLE_RATE


class SampleRecorder:
    def __init__(self, root: Path | str = "samples"):
        self.root = Path(root)
        self._lock = Lock()
        self._active: bool = False
        self._label: str = ""
        self._scenario: str = ""
        self._start_ts: float = 0.0
        self._duration: float = 0.0
        self._pcm_chunks: List[np.ndarray] = []
        self._sig_rows: List[dict] = []
        self._out_wav: Path | None = None
        self._out_json: Path | None = None

    def is_active(self) -> bool:
        return self._active

    def start(self, label: str, duration_sec: float = 5.0,
              scenario: str = "") -> Tuple[Path, Path]:
        """label 对应一级目录 (positive / negative_other / ...).
        scenario 若非空, 将作为文件名前缀便于后续按场景回归."""
        label = label.strip() or "unlabeled"
        ts = time.strftime("%Y%m%d_%H%M%S")
        stem = f"{scenario}_{ts}" if scenario else ts
        out_dir = self.root / label
        out_dir.mkdir(parents=True, exist_ok=True)
        with self._lock:
            self._active = True
            self._label = label
            self._scenario = scenario
            self._start_ts = time.time()
            self._duration = duration_sec
            self._pcm_chunks = []
            self._sig_rows = []
            self._out_wav = out_dir / f"{stem}.wav"
            self._out_json = out_dir / f"{stem}.jsonl"
        return self._out_wav, self._out_json

    def feed(self, pcm: np.ndarray, vad: float, face: float, mouth: float) -> bool:
        """返回 True 表示仍在录制, False 表示已自动结束。"""
        with self._lock:
            if not self._active:
                return False
            self._pcm_chunks.append(pcm.copy())
            try:
                rms = float(np.sqrt(np.mean((pcm.astype(np.float32) / 32768.0) ** 2) + 1e-12))
            except Exception:
                rms = 0.0
            self._sig_rows.append({
                "t": round(time.time() - self._start_ts, 3),
                "vad": round(float(vad), 3),
                "face": round(float(face), 3),
                "mouth": round(float(mouth), 3),
                "rms": round(rms, 4),
            })
            if time.time() - self._start_ts >= self._duration:
                self._finalize_locked()
                return False
            return True

    def stop(self) -> None:
        with self._lock:
            if self._active:
                self._finalize_locked()

    def _finalize_locked(self) -> None:
        if not self._active:
            return
        self._active = False
        if self._out_wav is None or self._out_json is None:
            return
        if self._pcm_chunks:
            audio = np.concatenate(self._pcm_chunks).astype(np.int16)
            with wave.open(str(self._out_wav), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(SAMPLE_RATE)
                wf.writeframes(audio.tobytes())
        with open(self._out_json, "w", encoding="utf-8") as f:
            for row in self._sig_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
