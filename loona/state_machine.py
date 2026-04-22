"""会话状态机 v2：worker 线程驱动，避免阻塞音频回调。

线程模型：
  audio_callback (sounddevice 内部)  ──► frames_queue
                                            │
                                            ▼
  worker_thread  ── pull frame ──► VAD/KWS/intent/state_machine ─► EventBus
                                            │
                                            ▼
                                          GUI(after) drains EventBus

KWS 比较重，每 KWS_EVERY_N 帧才跑一次（默认 3 帧 = 240ms 一次）。
LLM/TTS 都在各自子线程，不阻塞 worker。
"""
from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from . import FRAME_MS, SAMPLE_RATE
from .asr import StreamingASR
from .audio_stream import AudioStream
from .endpoint import Endpointer, EndpointConfig
from .events import EventBus
from .intent import IntentFuser, IntentSignals, IntentConfig
from .lipsync import LipSyncCorrelator
from .llm import reply_stream
from .tts import TTSPlayer
from .vad import SileroVAD


VOSK_DIR = Path(__file__).resolve().parent.parent / "models" / "vosk-model-small-cn-0.22"


# 无意义短音 / 误识别高频在头集（不应进入 LLM）
_MEANINGLESS_TOKENS = {
    "嗯", "呵", "哦", "哈", "诶", "喔", "咪", "啦", "呀",
    "雪", "雪雪", "嗯嗯", "嗯哦", "哈哈", "哈哈哈",
    "the", "a", "an", "yes", "no", "ok", "okay", "蛙", "哟",
}

# Vosk 中文模型偏爱误输出的兑底词（背景噪声/揮发生默认识别）
_VOSK_FILLER = {"那个", "这个", "什么", "怎么", "什么意思"}


def _is_meaningless(text: str) -> bool:
    """判断识别结果是否为无意义短音 / 高频兑底词。"""
    if not text:
        return True
    s = text.strip()
    if not s:
        return True
    # “字数 ≤ 1”或“在黑名单里”或“重复单一字符”都看作无意义
    if len(s) <= 1:
        return True
    if s in _MEANINGLESS_TOKENS:
        return True
    if len(set(s)) == 1 and len(s) <= 3:  # “嗯嗯嗯” “哦哦”
        return True
    return False

@dataclass
class DialogConfig:
    intent: IntentConfig = field(default_factory=lambda: IntentConfig(
        enter_threshold=0.50,        # 中途平衡：不容易误唤醒又不脱手
        enter_hold_ms=160,           # 160ms 持续（2 帧）
        cooldown_ms=2000,
        w_vad=0.45,
        w_noise=0.50,
    ))
    endpoint: EndpointConfig = field(default_factory=lambda: EndpointConfig(
        short_silence_ms=300,
        long_silence_ms=700,
        voice_threshold=0.35,
        min_speech_ms=200,
    ))
    pre_roll_seconds: float = 1.2      # 唤醒前 1.2s 音频补回，避免首字被吃
    capture_max_seconds: float = 6.0   # 最多 6s 强制结束，避免长句被截断
    misinterrupt_window_ms: int = 600
    misinterrupt_speech_ms: int = 300
    use_kws: bool = True
    use_wake_word: bool = True
    kws_every_n_frames: int = 3
    intent_publish_every_n: int = 2
    asr_rms_gate: float = 0.0          # 全部喂入，靠 Whisper 内置 VAD 修剪
    min_final_length: int = 2          # 识别结果低于此字数丢弃（除非含问号）


class DialogStateMachine:
    def __init__(
        self,
        bus: EventBus,
        device: Optional[int] = None,
        cfg: DialogConfig | None = None,
        face_provider: Optional[Callable[[], tuple[float, float, float]]] = None,
    ):
        self.bus = bus
        self.cfg = cfg or DialogConfig()
        self.face_provider = face_provider

        self.audio = AudioStream(device=device)
        self.vad: Optional[SileroVAD] = None
        self.kws = None
        self.fuser = IntentFuser(self.cfg.intent)
        self.endpointer = Endpointer(self.cfg.endpoint)
        self.tts = TTSPlayer()
        self.asr: Optional[StreamingASR] = None
        self.lipsync = LipSyncCorrelator()

        self.state: str = "IDLE"
        self._capture_started: float = 0.0
        self._tts_paused_for_check: bool = False
        self._pending_interrupt_ts: float = 0.0
        self._pending_interrupt_speech_ms: int = 0

        self._frame_idx: int = 0
        self._last_kws_score: float = 0.0
        self._stop_evt = threading.Event()
        self._worker: Optional[threading.Thread] = None

        # 多轮对话历史 [(user, assistant), ...]
        self.history: list[tuple[str, str]] = []
        self._cur_reply_buf: list[str] = []
        self._cur_user_text: str = ""
        # 同轮补充合并：记录上轮 final 时间和文本
        self._last_final_ts: float = 0.0
        self._last_user_text: str = ""
        # 误打断恢复：剩余未播句子
        self._pending_resume: list[str] = []
        # 兜底触发：连续 VAD 起点
        self._vad_run_start: float | None = None
        # 麦克风能量短窗（最近 ~250ms 共 3 帧 80ms）
        from collections import deque as _dq
        self._rms_hist: _dq = _dq(maxlen=3)
        # 自适应噪底：仅在 vad_p<0.2 的"安静帧"上更新，跟踪环境底噪 RMS
        self._noise_floor: float = 0.005   # 初始保守值
        self._noise_samples: _dq = _dq(maxlen=50)   # 4s 窗口

    # ============== 启动 / 停止 ==============
    def start(self) -> None:
        if not VOSK_DIR.exists():
            self.bus.put("error", f"Vosk 模型不存在: {VOSK_DIR}")

        # 懒加载重对象（避免阻塞 UI）
        try:
            self.bus.put("log", "加载 Silero VAD...")
            self.vad = SileroVAD()
        except Exception as e:
            self.bus.put("error", f"VAD 加载失败: {e}")
            return

        if self.cfg.use_kws:
            try:
                from .kws import KWS
                self.bus.put("log", "加载 KWS (openWakeWord)...")
                self.kws = KWS()
            except Exception as e:
                self.bus.put("log", f"KWS 加载失败（跳过）: {e}")
                self.kws = None
        else:
            self.bus.put("log", "无唤醒词模式：已禁用 KWS")

        self.tts.start()
        self.audio.start()
        self._goto("IDLE")
        self._stop_evt.clear()
        self._worker = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker.start()
        # 后台预加载 ASR（Whisper 首次下载~460MB），不阻塞唤醒后的识别
        threading.Thread(target=self._preload_asr, daemon=True).start()
        self.bus.put("log", "持续监听已启动")

    def _preload_asr(self) -> None:
        if self.asr is not None:
            return
        # 优先尝试 SenseVoice (sherpa-onnx)：中文准确率明显高于 Whisper-small
        try:
            from .asr_sensevoice import SenseVoiceASR
            self.bus.put("log", "后台加载 SenseVoice ASR (sherpa-onnx)...")
            self.asr = SenseVoiceASR()
            self.bus.put("log", "✅ SenseVoice 已就绪")
            return
        except FileNotFoundError as e:
            self.bus.put("log", f"SenseVoice 模型缺失，尝试 Whisper：{e}")
        except Exception as e:
            self.bus.put("log", f"SenseVoice 加载失败 ({e})，尝试 Whisper")
        # 回退 Whisper
        try:
            from .asr_whisper import WhisperASR
            self.bus.put("log", "后台加载 Whisper ASR (首次会下载 ~460MB 模型)...")
            asr = WhisperASR(model_name="small", language="zh")
            self.asr = asr
            self.bus.put("log", "✅ Whisper 已就绪")
        except Exception as e:
            self.bus.put("log", f"Whisper 不可用 ({e})，回退 Vosk")
            try:
                self.asr = StreamingASR(VOSK_DIR)
                self.bus.put("log", "✅ Vosk 已就绪")
            except Exception as e2:
                self.bus.put("error", f"ASR 初始化失败: {e2}")

    def stop(self) -> None:
        self._stop_evt.set()
        self.audio.stop()
        self.tts.stop()
        if self._worker:
            self._worker.join(timeout=2.0)
        self.bus.put("log", "已停止")

    def force_capture(self) -> None:
        """外部手动触发一次 CAPTURE（调试用）。"""
        if self.state == "IDLE":
            self._enter_capture()
        else:
            self.bus.put("log", f"当前状态 {self.state}，无法手动触发")

    # ============== Worker 线程 ==============
    def _worker_loop(self) -> None:
        while not self._stop_evt.is_set():
            try:
                pcm = self.audio.frames_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                self._process_frame(pcm)
            except Exception as e:
                self.bus.put("error", f"frame 异常: {e}")

    def _process_frame(self, pcm: np.ndarray) -> None:
        self._frame_idx += 1

        # VAD 每帧
        try:
            vad_p = self.vad.process_chunk(pcm) if self.vad else 0.0
        except Exception:
            vad_p = 0.0

        # KWS 降频
        if self.kws is not None and self._frame_idx % self.cfg.kws_every_n_frames == 0:
            try:
                self._last_kws_score = self.kws.process_chunk(pcm)
            except Exception:
                self._last_kws_score = 0.0
        kws_p = self._last_kws_score

        # 视觉信号
        face_p, dist, noise_p = 0.5, 0.6, 0.0
        mouth_p = 0.0
        if self.face_provider is not None:
            try:
                ret = self.face_provider()
                if len(ret) >= 4:
                    face_p, dist, noise_p, mouth_p = ret[0], ret[1], ret[2], ret[3]
                else:
                    face_p, dist, noise_p = ret[0], ret[1], ret[2]
            except Exception:
                pass

        sig = IntentSignals(vad_p=vad_p, kws_p=kws_p, face_p=face_p,
                            distance_m=dist, noise_p=noise_p, mouth_p=mouth_p)
        score, triggered = self.fuser.update_and_check(sig)

        # 推入 LipSync：用 VAD 概率代表音频活跃度
        now_ts = time.time()
        self.lipsync.push_audio(now_ts, vad_p)
        lip = self.lipsync.compute(now_ts)

        if self._frame_idx % self.cfg.intent_publish_every_n == 0:
            # 计算 mic RMS 作为音量指示
            try:
                rms = float(np.sqrt(np.mean((pcm.astype(np.float32) / 32768.0) ** 2)))
                mic_level = min(1.0, rms * 5.0)  # 适当放大便于可视化
            except Exception:
                mic_level = 0.0
            self.bus.put("intent", {"score": score, "vad": vad_p, "kws": kws_p,
                                     "face": face_p, "noise": noise_p,
                                     "lip": lip,
                                     "mouth": mouth_p,
                                     "mic": mic_level,
                                     "state": self.state,
                                     "dropped": self.audio.dropped})

        # 状态分发
        if self.state == "IDLE":
            # 阈值熔断恢复：到时后还原到默认 0.50
            if hasattr(self, "_threshold_relax_at") and self._threshold_relax_at and time.time() >= self._threshold_relax_at:
                self.fuser.cfg.enter_threshold = 0.50
                self._threshold_relax_at = 0.0
                self.bus.put("log", "🔊 阈值已恢复到 0.50")
            # 麦克风能量预门控：最近 200ms 内必须出现真实语音能量，避免 VAD 在底噪上幻报触发
            try:
                rms_now = float(np.sqrt(np.mean((pcm.astype(np.float32) / 32768.0) ** 2)))
            except Exception:
                rms_now = 0.0
            self._rms_hist.append(rms_now)
            recent_max_rms = max(self._rms_hist) if self._rms_hist else 0.0

            # 自适应噪底：在"真正持续安静"时（vad_p<0.1）采样底噪估计
            # 用更严格的阈值避免把用户停顿间隙当噪底，保持估计偏低
            if vad_p < 0.1:
                self._noise_samples.append(rms_now)
                if len(self._noise_samples) >= 20:
                    # 用 25% 分位数（更接近真实底噪），避免被偶发咳嗽拉高
                    sorted_samples = sorted(self._noise_samples)
                    self._noise_floor = sorted_samples[len(sorted_samples) // 4]
            # SNR 要求：触发时能量必须 ≥ 噪底 × 2.5，且绝对值 ≥ 0.006
            # （0.006 适配偏低音量的麦克风；更严的过滤交给摄像头同步与录音后 3 条规则）
            snr_min = max(0.006, self._noise_floor * 2.5)

            if triggered and recent_max_rms < snr_min:
                # Silero 报有声音但能量不够 SNR → 拒绝唤醒
                triggered = False
                self.fuser.reset_cooldown()
                self.bus.put("log", f"❌ 拒绝唤醒：SNR 不足 (max_rms={recent_max_rms:.4f} < {snr_min:.4f}, 噪底={self._noise_floor:.4f})")

            # 兜底触发：最近 1.5s 滑动窗口投票（更稳健于带停顿的语流）
            #   - 任何一帧 vad>=0.5 且 rms>=0.010 且 mouth>=0.30 → 计 1 票
            #   - 1.5s 窗口（18 帧）≥ 11 票 + max_rms 充足 + face≥0.3
            #   - 同时窗口内至少 6 帧 mouth_p ≥ 0.30 才允许（强制持续口型动作）
            if not triggered and (now_ts - self.fuser._last_trigger_ts) >= (self.fuser.cfg.cooldown_ms / 1000):
                vote = 1 if (vad_p >= 0.5 and rms_now >= 0.010 and mouth_p >= 0.30) else 0
                if not hasattr(self, "_voice_votes"):
                    from collections import deque as _dq
                    self._voice_votes: _dq = _dq(maxlen=18)
                    self._mouth_votes: _dq = _dq(maxlen=18)
                self._voice_votes.append(vote)
                self._mouth_votes.append(1 if mouth_p >= 0.30 else 0)
                votes_now = sum(self._voice_votes)
                mouth_active_count = sum(self._mouth_votes)
                if (votes_now >= 11
                        and mouth_active_count >= 6
                        and recent_max_rms >= max(0.012, self._noise_floor * 3.0)
                        and face_p >= 0.3):
                    triggered = True
                    self._voice_votes.clear()
                    self._mouth_votes.clear()
                    self.fuser._last_trigger_ts = now_ts  # 让冗余触发也走冷却
                    self.bus.put("log", f"兜底触发：滑动窗口语音 (votes={votes_now}/18 mouth_active={mouth_active_count}/18 max_rms={recent_max_rms:.3f})")
            if triggered:
                self._enter_capture()
        elif self.state == "CAPTURE":
            self._capture_feed(pcm, vad_p, mouth_p, face_p)
        elif self.state == "SPEAK":
            self._speak_check_interrupt(vad_p, score, triggered)

    # ============== 状态切换 ==============
    def _goto(self, new_state: str) -> None:
        if new_state != self.state:
            self.bus.put("state", {"from": self.state, "to": new_state})
            self.state = new_state

    # ---- CAPTURE ----
    def _enter_capture(self) -> None:
        if self.asr is None:
            self.bus.put("log", "⚠ ASR 还在加载中，请稍候再试...")
            self._goto("IDLE")
            return
        self.asr.reset()
        self.endpointer.reset()
        self._capture_started = time.time()
        self._capture_t0 = time.time()  # 计时开始

        pre = self.audio.ring.snapshot_last(self.cfg.pre_roll_seconds)
        if len(pre) > 0:
            self.asr.feed(pre)
        # 兑底触发：脸 + 嘴 + 语音任二同时出现，或者连续 VAD 足够强
        # 重置 _face_lost_start在进入 CAPTURE 时会被设为 None
        self._face_lost_start = None
        self._silence_run = 0
        self._last_partial = ""
        # 口型同步统计：录音期间统计 vad 活跃帧 / 其中口型也活跃的帧
        # 用于判停时识别"旁人说话"——录音里有语音但用户没张嘴
        self._cap_voice_frames = 0
        self._cap_voice_with_mouth = 0
        self._cap_face_frames = 0
        self._cap_total_frames = 0
        self._goto("CAPTURE")
        # “在听”反馈：Loona 明确告知用户已听
        self.bus.put("listening", True)
        self.bus.put("log", f"🎤 承接 (pre-roll={len(pre)/SAMPLE_RATE:.2f}s) 请说话……")

    def _capture_feed(self, pcm: np.ndarray, vad_p: float, mouth_p: float = 0.0,
                       face_p: float = 0.5) -> None:
        if self.asr is None:
            return
        # 能量 + 嘴动 联合门控：有语音能量或明显张嘴都馁送入 ASR
        try:
            rms = float(np.sqrt(np.mean((pcm.astype(np.float32) / 32768.0) ** 2)))
        except Exception:
            rms = 0.0
        # 始终喂入 ASR（asr_rms_gate=0 时），由 Whisper 内部 VAD 修剪
        # 仅用 vad_p 跟踪静音段长度（用于 low_energy 兜底判停）
        self.asr.feed(pcm)
        if vad_p >= 0.3 or mouth_p >= 0.4 or rms >= 0.003:
            self._silence_run = 0
        else:
            self._silence_run = getattr(self, "_silence_run", 0) + 1

        # 口型同步统计：每个语音活跃帧检查口型是否也活跃
        # 用于判定"旁人说话"——录音里有语音但用户嘴没动
        self._cap_total_frames += 1
        if face_p >= 0.4:
            self._cap_face_frames += 1
        voice_frame = (vad_p >= 0.4) or (rms >= 0.012)
        if voice_frame:
            self._cap_voice_frames += 1
            # 嘴型活跃阈值 0.25：接纳轻幅度嘴动（朝诵/轻声说话）
            if mouth_p >= 0.25:
                self._cap_voice_with_mouth += 1
        # 1.5 秒无任何活跃信号就兜底判停
        low_energy_too_long = self._silence_run * FRAME_MS >= 1500
        partial = self.asr.partial()
        if partial != getattr(self, "_last_partial", ""):
            self._last_partial = partial
            self.bus.put("partial", partial)
            if partial:
                self.bus.put("log", f"… 识别中: {partial!r}")

        # 嘴补偿 VAD：轻语音低 VAD 但嘴明显在动 → 报告“还在说”
        if mouth_p > 0.45 and vad_p < 0.5:
            effective_vad = min(0.6, vad_p + 0.2)
        else:
            effective_vad = vad_p

        # 脸跟踪：连续丢失脸 → 提前判停（用户走开/转身）
        if face_p < 0.2:
            if not hasattr(self, "_face_lost_start") or self._face_lost_start is None:
                self._face_lost_start = time.time()
        else:
            self._face_lost_start = None
        face_lost_too_long = (
            self._face_lost_start is not None
            and (time.time() - self._face_lost_start) > 3.0
        )

        is_end, reason = self.endpointer.update(effective_vad, FRAME_MS, partial)
        too_long = (time.time() - self._capture_started) > self.cfg.capture_max_seconds
        if face_lost_too_long and (time.time() - self._capture_started) > 1.0:
            is_end = True
            reason = "face_lost"
        if low_energy_too_long and (time.time() - self._capture_started) > 1.5:
            is_end = True
            reason = "low_energy"

        # === 录音中实时口型同步校验（早期熔断，节省 ASR 计算 + 解放麦克风）===
        # 录音 ≥1s 且语音帧 ≥6（约 0.5s 有效语音）时，若嘴部同步率 <30% → 丢弃旁人语音
        elapsed_cap = time.time() - self._capture_started
        if elapsed_cap >= 1.0 and self._cap_voice_frames >= 6:
            sync_ratio = self._cap_voice_with_mouth / self._cap_voice_frames
            if sync_ratio < 0.30:
                self.bus.put(
                    "log",
                    f"🚫 实时同步校验失败：voice={self._cap_voice_frames} "
                    f"mouth_sync={sync_ratio:.0%} (<30%) → 判定旁人语音，丢弃",
                )
                try:
                    self.asr.reset()
                except Exception:
                    pass
                self._goto("IDLE")
                self.fuser.reset_cooldown()
                return

        if is_end or too_long:
            t_asr = time.time()
            final = self.asr.flush_final()
            asr_ms = int((time.time() - t_asr) * 1000)
            cap_ms = int((time.time() - self._capture_t0) * 1000)
            if too_long and not is_end:
                reason = "max_duration"
            self.bus.put("log", f"判停: {reason}  capture={cap_ms}ms asr_flush={asr_ms}ms")
            self.bus.put("log", f"📜 ASR原文: {final!r}")
            self.bus.put("final", final)

            # ===== 口型-语音同步校验：识别为"旁人语音"则丢弃 =====
            # 摄像头是主要授权方：必须看到用户在张嘴说话才接受识别结果
            if final:
                vf = self._cap_voice_frames
                vm = self._cap_voice_with_mouth
                ff = self._cap_face_frames
                tf = max(1, self._cap_total_frames)
                face_ratio = ff / tf
                mouth_sync = (vm / vf) if vf > 0 else 0.0
                # 规则 1：录音里没有人脸或人脸<30% 时间在线 → 直接丢弃（用户根本没在镜头里）
                if face_ratio < 0.30:
                    self.bus.put("log",
                        f"🚫 丢弃：录音期间用户不在镜头 face_ratio={face_ratio:.2f} text={final!r}")
                    self._goto("IDLE")
                    return
                # 规则 2：有语音但口型同步比例 < 35% → 旁人说话
                #   考虑朋诵诗句、轻声讲话等场景下嘴动幅度小，阈值调为 35%
                if vf >= 6 and mouth_sync < 0.35:
                    self.bus.put("log",
                        f"🚫 丢弃旁人语音 voice={vf} mouth_sync={mouth_sync:.2f} face_ratio={face_ratio:.2f} text={final!r}")
                    self._goto("IDLE")
                    return
                # 规则 3：录音里"用户说话动作"完全为 0 → 丢弃（嘴一动都没动）
                #   即使 vf 不足 8 帧（短录音），只要 mouth 全程接近 0 也丢弃
                if vm == 0 and vf >= 4:
                    self.bus.put("log",
                        f"🚫 丢弃：用户嘴部全程未动 voice={vf} mouth_active=0 text={final!r}")
                    self._goto("IDLE")
                    return

            # 无意义短音 / 噪声 过滤（唤醒场景 case 4/5）
            if final and _is_meaningless(final):
                self.bus.put("log", f"过滤无意义短音: {final!r}")
                self._goto("IDLE")
                return

            # "全英文 + 很短"场景：Vosk 中文模型遇到噪声常输出单个英文 token 如 'the'，丢弃
            # 注意：纯数字串（如 "12345" "2024"）属于合法识别，不丢
            if (final and len(final) <= 4
                    and all(c.isascii() for c in final)
                    and not any(c.isdigit() for c in final)):
                self.bus.put("log", f"过滤可疑英文误识别: {final!r}")
                self._goto("IDLE")
                return

            # 过滤 Vosk 常见兑底词（陧20字以内，且不是问句）
            if final and len(final) <= 5 and final in _VOSK_FILLER:
                self.bus.put("log", f"过滤可疑兑底词: {final!r}")
                self._goto("IDLE")
                return

            # 太短且不含问号/命令词 → 大概率是误识别，丢弃
            _CMD_HINT = ("什么", "怎么", "怎样", "有没", "谁", "哪", "为什",
                          "?", "？", "吗", "呢", "看", "听", "帮", "告诉", "说")
            if (final and len(final) < self.cfg.min_final_length
                    and not any(w in final for w in _CMD_HINT)):
                self.bus.put("log", f"过滤过短识别: {final!r}")
                self._goto("IDLE")
                return

            if final:
                # 同轮补充合并：上轮 final 后 1.5s 内又说话 → 合并
                now = time.time()
                if (self._last_user_text and
                        now - self._last_final_ts <= 1.5):
                    merged = self._last_user_text + "，" + final
                    self.bus.put("log", f"🔗 同轮补充合并: {final!r} → {merged!r}")
                    self._last_final_ts = now
                    self._last_user_text = merged
                    self._save_recognized(merged, replace_last=True)
                else:
                    self._last_final_ts = now
                    self._last_user_text = final
                    self._save_recognized(final, replace_last=False)
                self._empty_run = 0  # 清零熔断计数
                self._goto("IDLE")
                self.fuser.reset_cooldown()
            else:
                self.bus.put("log", "空识别，回到 IDLE")
                # 连续空识别熔断：≥3 次 → 临时抬高阈值 6 秒
                self._empty_run = getattr(self, "_empty_run", 0) + 1
                if self._empty_run >= 3:
                    self.fuser.cfg.enter_threshold = min(0.75, self.fuser.cfg.enter_threshold + 0.08)
                    self._threshold_relax_at = time.time() + 6.0
                    self.bus.put("log", f"🔇 连续 {self._empty_run} 次空识别，临时抬高阈值至 {self.fuser.cfg.enter_threshold:.2f}（6s 后恢复）")
                    self._empty_run = 0
                self._goto("IDLE")

    # ---- THINK + SPEAK ----
    def _enter_think(self, user_text: str) -> None:
        self._goto("THINK")
        self.bus.put("log", f"🤔 思考: {user_text!r}")
        # 推送用户轮到 GUI 对话面板
        self._cur_user_text = user_text
        self._cur_reply_buf = []
        self.bus.put("turn", {"role": "user", "text": user_text})

        def _job():
            got_any = False
            try:
                first = True
                self._pending_resume = []
                for sentence in reply_stream(user_text, history=self.history):
                    got_any = True
                    if first:
                        self._goto("SPEAK")
                        first = False
                    self._cur_reply_buf.append(sentence)
                    self._pending_resume.append(sentence)
                    self.bus.put("speak", sentence)
                    self.tts.speak(sentence)
                if got_any:
                    full_reply = "".join(self._cur_reply_buf)
                    self.history.append((user_text, full_reply))
                    if len(self.history) > 12:
                        self.history = self.history[-12:]
                    self.bus.put("turn", {"role": "assistant", "text": full_reply})
                    self.tts.end_of_reply(on_finish=self._on_speak_finish)
                else:
                    # 理论上不会走到这里（fallback 总会返回文本）
                    fb = "嗯……我还在思考，过会儿再聊好吗？"
                    self.bus.put("turn", {"role": "assistant", "text": fb})
                    self.bus.put("speak", fb)
                    self.tts.speak(fb)
                    self.tts.end_of_reply(on_finish=self._on_speak_finish)
                    self._goto("SPEAK")
            except Exception as e:
                self.bus.put("error", f"LLM/TTS 异常: {e}")
                fb = f"哎呀我刚才走神了，你说的是「{user_text}」对吗？"
                self.history.append((user_text, fb))
                self.bus.put("turn", {"role": "assistant", "text": fb})
                self.bus.put("speak", fb)
                try:
                    self.tts.speak(fb)
                    self.tts.end_of_reply(on_finish=self._on_speak_finish)
                    self._goto("SPEAK")
                except Exception:
                    self._goto("IDLE")

        threading.Thread(target=_job, daemon=True).start()

    # ---- 保存识别结果（不再调用 LLM/TTS）----
    def _save_recognized(self, text: str, replace_last: bool = False) -> None:
        self.bus.put("turn", {"role": "user", "text": text,
                                "replace_last": replace_last,
                                "ts": time.time()})
        self.bus.put("log", f"✅ 已保存: {text!r}")

    def _on_speak_finish(self) -> None:
        self.bus.put("log", "✅ 播报完成")
        self._goto("IDLE")
        self.fuser.reset_cooldown()

    # ---- SPEAK 期间打断检测 ----
    def _speak_check_interrupt(self, vad_p: float, score: float, triggered: bool) -> None:
        now = time.time()
        if self._tts_paused_for_check:
            if vad_p >= 0.5:
                self._pending_interrupt_speech_ms += FRAME_MS
            elapsed_ms = (now - self._pending_interrupt_ts) * 1000
            if elapsed_ms >= self.cfg.misinterrupt_window_ms:
                if self._pending_interrupt_speech_ms >= self.cfg.misinterrupt_speech_ms:
                    self.bus.put("log", "🛑 用户打断，进入新一轮承接")
                    self.tts.stop()
                    self._tts_paused_for_check = False
                    self._enter_capture()
                else:
                    self.bus.put("log", "↩️ 误打断，恢复播报")
                    self.tts.resume()
                    self._tts_paused_for_check = False
            return

        if triggered or score > self.fuser.cfg.enter_threshold * 0.95:
            self.tts.pause()
            self._tts_paused_for_check = True
            self._pending_interrupt_ts = now
            self._pending_interrupt_speech_ms = FRAME_MS if vad_p >= 0.5 else 0
            self.bus.put("log", f"⏸ 暂停 TTS 观察 {self.cfg.misinterrupt_window_ms}ms (score={score:.2f})")
