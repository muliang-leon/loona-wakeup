"""Loona 多模态唤醒（极简版）。

只有一件事：在『摄像头里能看到本人』+『嘴在动』+『有人声』三者**同步**成立时，
触发一次唤醒事件。不做 ASR、不做 LLM、不做 TTS。

模块：
- audio_stream: 持续麦克风采集 + 帧队列
- vad:          Silero VAD 帧级语音活动检测
- camera:       摄像头追踪（人脸 + 嘴部运动）
- wake:         多模态同步唤醒门
- recorder:     正/负样例录制（音频 + 信号 JSONL）
- events:       事件总线
"""

SAMPLE_RATE = 16000
FRAME_MS = 80
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000  # 1280

__all__ = ["SAMPLE_RATE", "FRAME_MS", "FRAME_SAMPLES"]
