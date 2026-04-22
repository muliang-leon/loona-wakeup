"""Loona 语音交互 v2 核心包。

模块组织：
- audio_stream: 持续麦克风采集 + 环形缓冲（不再"唤醒后再开监听"）
- vad: Silero VAD 帧级语音活动检测
- kws: openWakeWord 快捷唤醒词通道
- intent: 多模态意图融合器（VAD + KWS + 注意力）
- asr: 流式 Vosk ASR（增量+最终结果）
- endpoint: 双层判停（短/长静音 + 句末完整度）
- tts: 句级流式可打断 TTS 播放器
- llm: LLM 客户端（Pollinations 兜底 / 可换 OpenAI 兼容）
- state_machine: 6 状态会话状态机（IDLE/LISTEN/CAPTURE/THINK/SPEAK/异常）
- events: 事件总线类型定义
"""

SAMPLE_RATE = 16000
FRAME_MS = 80
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000  # 1280

__all__ = ["SAMPLE_RATE", "FRAME_MS", "FRAME_SAMPLES"]
