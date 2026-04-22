"""Loona 语音唤醒主程序。

实时从麦克风读取音频，喂给 openWakeWord 检测唤醒词。
触发时打印事件、写日志，并调用 on_wake() 回调（留给上层业务接入）。
"""
from __future__ import annotations

import os
import sys
import time
import queue
import logging
from pathlib import Path
from datetime import datetime

import yaml
import numpy as np
import sounddevice as sd
from openwakeword.model import Model
import openwakeword


# ---------- 配置加载 ----------
CONFIG_PATH = Path(__file__).parent / "config.yaml"
with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    CFG = yaml.safe_load(f)


# ---------- 日志 ----------
log_file = Path(CFG["logging"]["file"])
log_file.parent.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(log_file, encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ] if CFG["logging"]["console"] else [logging.FileHandler(log_file, encoding="utf-8")],
)
log = logging.getLogger("loona-wake")


# ---------- 业务回调（这里是占位，上层接你的注意力模块/ASR/硬件） ----------
def on_wake(keyword: str, score: float, ts: float) -> None:
    """唤醒触发时被调用。改成你需要的动作即可。"""
    log.info(f"==> 触发业务回调: keyword={keyword} score={score:.3f}")
    # 例如：
    # notify_attention_module(event="speech_directed", score=score)
    # start_asr_recording(duration_sec=5)


# ---------- 主流程 ----------
def main() -> None:
    # 首次运行下载预训练模型（约 100MB）
    log.info("准备 openWakeWord 预训练模型（首次运行会下载）...")
    try:
        openwakeword.utils.download_models()
    except Exception as e:
        log.warning(f"自动下载失败（可能已下载或网络问题）: {e}")

    log.info(f"加载唤醒模型: {CFG['wakeword']['models']}")
    oww = Model(
        wakeword_models=CFG["wakeword"]["models"],
        inference_framework="onnx",
    )

    threshold = float(CFG["wakeword"]["threshold"])
    trigger_frames = int(CFG["wakeword"]["trigger_frames"])
    cooldown_sec = float(CFG["wakeword"]["cooldown_sec"])
    sample_rate = int(CFG["audio"]["sample_rate"])
    chunk_size = int(CFG["audio"]["chunk_size"])
    device = CFG["audio"]["device"]

    # 状态：每个唤醒词单独计数 + 单独冷却
    above_count: dict[str, int] = {}
    last_trigger: dict[str, float] = {}

    audio_q: "queue.Queue[np.ndarray]" = queue.Queue()

    def audio_cb(indata, frames, time_info, status):
        if status:
            log.warning(f"音频流状态: {status}")
        # indata: float32 [-1, 1] -> int16 PCM
        pcm = (indata[:, 0] * 32767).astype(np.int16)
        audio_q.put(pcm)

    log.info(f"打开麦克风: device={device} sr={sample_rate} chunk={chunk_size}")
    log.info(f"阈值={threshold}  连续帧={trigger_frames}  冷却={cooldown_sec}s")
    log.info("开始监听...  请说唤醒词（hey jarvis / alexa）。Ctrl+C 退出。")
    log.info("-" * 60)

    with sd.InputStream(
        samplerate=sample_rate,
        blocksize=chunk_size,
        channels=1,
        dtype="float32",
        device=device,
        callback=audio_cb,
    ):
        try:
            while True:
                pcm = audio_q.get()
                scores = oww.predict(pcm)
                now = time.time()
                for name, score in scores.items():
                    if score >= threshold:
                        above_count[name] = above_count.get(name, 0) + 1
                    else:
                        above_count[name] = 0

                    if above_count[name] >= trigger_frames:
                        if now - last_trigger.get(name, 0) >= cooldown_sec:
                            ts_str = datetime.fromtimestamp(now).strftime("%H:%M:%S")
                            log.info(f"[WAKE] {name}  score={score:.3f}  at {ts_str}")
                            last_trigger[name] = now
                            try:
                                on_wake(name, float(score), now)
                            except Exception as e:
                                log.error(f"on_wake 回调出错: {e}")
                        above_count[name] = 0
        except KeyboardInterrupt:
            log.info("\n收到 Ctrl+C，退出。")


if __name__ == "__main__":
    main()
