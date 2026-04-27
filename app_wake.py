"""Loona 多模态同步唤醒 - 调试 GUI。

摄像头预览 + 短窗/长窗触发统计 + 场景化样例录制 + 实时反馈按钮。
唤醒触发: 蜂鸣 + 计数横幅 + 日志。
"""
from __future__ import annotations

import queue
import threading
import time
import tkinter as tk
import winsound
from pathlib import Path
from tkinter import ttk, scrolledtext
from typing import Optional

import numpy as np
import sounddevice as sd

from loona import FRAME_SAMPLES
from loona.audio_stream import AudioStream
from loona.camera import CameraTracker
from loona.events import EventBus
from loona.recorder import SampleRecorder
from loona.vad import SileroVAD
from loona.wake import WakeConfig, WakeGate, WakeSignals

try:
    from loona.wakeword import LoonaWakeWord
except Exception:
    LoonaWakeWord = None  # type: ignore

try:
    import cv2  # noqa: F401
    from PIL import Image, ImageTk
    _HAS_CV = True
except Exception:
    _HAS_CV = False


SAMPLES_DIR = Path(__file__).parent / "samples"


# ============================================================
# 样例采集场景定义 (key, 一级目录, 场景前缀, 时长秒, 标题, 操作引导)
#   - 覆盖 path A (同步) / B (后置注视) / B2 (先说再看) / C (关键词) 正例
#   - 覆盖 "有脸旁人说话 / 背镜头 / 电视 / 安静 / 自言自语" 等负例
#   - 场景前缀会写入文件名, 便于后续按场景做回归统计
# ============================================================
SCENARIOS: list[dict] = [
    # ---- 正例: 同步型 (path A) ----
    {"group": "✅ 正例 · 同步型 (path A)", "key": "a_near", "dir": "positive",
     "dur": 5.0, "title": "近距离正面说一句", "need": True,
     "hint": "坐在屏幕前 ~50cm, 正对摄像头, 清晰说一句自然指令\n"
             "例: 今天天气怎么样 / 打开音乐 / 露娜你好"},
    {"group": "✅ 正例 · 同步型 (path A)", "key": "a_mid", "dir": "positive",
     "dur": 5.0, "title": "中距离(~1m)正面说一句", "need": True,
     "hint": "坐退到约 1 米, 正对镜头, 说一句自然指令"},
    {"group": "✅ 正例 · 同步型 (path A)", "key": "a_far", "dir": "positive",
     "dur": 5.0, "title": "远距离(~2m)稍大声说一句", "need": True,
     "hint": "站到2 米外, 正对镜头, 稍微提高音量说一句"},
    {"group": "✅ 正例 · 同步型 (path A)", "key": "a_tilt", "dir": "positive",
     "dur": 5.0, "title": "侧脸约30°对视说话", "need": True,
     "hint": "头略侧(~30°)但眼睛看镜头, 说一句"},
    {"group": "✅ 正例 · 同步型 (path A)", "key": "a_short", "dir": "positive",
     "dur": 5.0, "title": "只说单词", "need": True,
     "hint": "正对镜头, 只说一个词, 如 '你好' / '在吗'"},
    {"group": "✅ 正例 · 同步型 (path A)", "key": "a_long", "dir": "positive",
     "dur": 7.0, "title": "说较长一句", "need": True,
     "hint": "正对镜头, 说一句较长话(5-10秒), 如'帮我把客厅灯打开并调到暖色'"},

    # ---- 正例: 后置注视 (path B) ----
    {"group": "✅ 正例 · 后置注视 (path B)", "key": "b_turn_to_look", "dir": "positive",
     "dur": 7.0, "title": "先低头/侧转说, 说完再抬头盯镜头", "need": True,
     "hint": "低头或看别处说完一句, 再抬头正对镜头保持 2 秒\n"
             "(voice 在前, face 在后)"},

    # ---- 正例: 先说后看 (path B2, 盲说凑脸) ----
    {"group": "✅ 正例 · 先说再看 (path B2)", "key": "b2_blind_then_look", "dir": "positive",
     "dur": 7.0, "title": "先出画说话, 再凑脸回镜头", "need": True,
     "hint": "脸移出画面或完全背对, 说一句, 然后回身把脸凑到摄像头前保持 2 秒\n"
             "(voice 集中前段, mouth/face 集中后段)"},

    # ---- 正例: 关键词"露娜" (path C) ----
    {"group": "✅ 正例 · 关键词 (path C)", "key": "c_kw_near", "dir": "positive",
     "dur": 4.0, "title": "近场说'露娜' + 一句指令", "need": True,
     "hint": "近距离, 先说'露娜', 稍停顿再说一句指令"},
    {"group": "✅ 正例 · 关键词 (path C)", "key": "c_kw_offscreen", "dir": "positive",
     "dur": 4.0, "title": "背对镜头只喊'露娜'", "need": True,
     "hint": "背对或离开画面, 清晰喊'露娜'一声\n(用来验证 path C 不依赖人脸)"},

    # ---- 负例: 旁人/自言自语 (有脸) ----
    {"group": "❌ 负例 · 画面里有用户但不应唤醒", "key": "n_listen", "dir": "negative_other",
     "dur": 6.0, "title": "我只是在听, 不说话", "need": True,
     "hint": "正对镜头但不说话, 保持自然表情(可眨眼/轻微表情)\n"
             "目的: 确保 face 高但 voice 低时不误唤醒"},
    {"group": "❌ 负例 · 画面里有用户但不应唤醒", "key": "n_hum", "dir": "negative_other",
     "dur": 6.0, "title": "咳嗽/哼歌/笑/叹气", "need": True,
     "hint": "正对镜头, 做非指令性发声:咳嗽/哼歌/笑/'嗯嗯'/叹气等"},
    {"group": "❌ 负例 · 画面里有用户但不应唤醒", "key": "n_self_mutter", "dir": "negative_other",
     "dur": 6.0, "title": "自言自语/数数/读书", "need": True,
     "hint": "正对镜头, 自言自语或数数, 语气平淡不是对机器说话"},
    {"group": "❌ 负例 · 画面里有用户但不应唤醒", "key": "n_other_in_view", "dir": "negative_other",
     "dur": 6.0, "title": "两人对话(用户不说话)", "need": True,
     "hint": "用户在镜头里听, 由旁人(或手机/电脑里的人)说话\n"
             "目的: 同步条件下旁人声音不应触发"},

    # ---- 负例: 背镜头 / 画面无脸 ----
    {"group": "❌ 负例 · 无脸", "key": "n_offscreen_talk", "dir": "negative_offscreen",
     "dur": 6.0, "title": "画面外有人在说话",
     "hint": "摄像头里没有人, 隔壁/画面外有真人说话"},
    {"group": "❌ 负例 · 无脸", "key": "n_walk_by", "dir": "negative_offscreen",
     "dur": 6.0, "title": "人只是走过镜头(无说话)",
     "hint": "安静环境下, 人短暂从镜头前走过, 不说话"},

    # ---- 负例: 电视/扬声器 ----
    {"group": "❌ 负例 · 电视/扬声器", "key": "n_tv_with_face", "dir": "negative_tv",
     "dur": 6.0, "title": "电视在响, 用户正对镜头(不说)",
     "hint": "电视/音箱播放语音, 用户在镜头里安静听"},
    {"group": "❌ 负例 · 电视/扬声器", "key": "n_tv_no_face", "dir": "negative_tv",
     "dur": 6.0, "title": "电视在响, 画面里无人",
     "hint": "电视/音箱播放语音, 摄像头里没人"},

    # ---- 负例: 安静 ----
    {"group": "❌ 负例 · 安静", "key": "n_silence_with_face", "dir": "negative_silence",
     "dur": 5.0, "title": "安静房间 + 用户在画面内",
     "hint": "完全安静, 用户正对镜头不出声"},
    {"group": "❌ 负例 · 安静", "key": "n_silence_empty", "dir": "negative_silence",
     "dur": 5.0, "title": "安静房间 + 无人",
     "hint": "完全安静, 摄像头里没有人"},

    # ---- 唤醒词模板 ----
    {"group": "🎤 唤醒词模板 (用于 DTW 匹配)", "key": "kws_near", "dir": "wakeword",
     "dur": 1.5, "title": "近场清晰说'露娜'",
     "hint": "贴近麦克风 ~20cm, 倒计时后立即清晰说'露娜'一遍"},
    {"group": "🎤 唤醒词模板 (用于 DTW 匹配)", "key": "kws_normal", "dir": "wakeword",
     "dur": 1.5, "title": "常规距离说'露娜'",
     "hint": "~50cm, 倒计时后立即说'露娜'"},
    {"group": "🎤 唤醒词模板 (用于 DTW 匹配)", "key": "kws_slow", "dir": "wakeword",
     "dur": 1.5, "title": "稍慢地说'露 娜'",
     "hint": "倒计时后, 拖长一点说 '露 娜'"},
]


class WakeWorker:
    """音频帧 → VAD → 与摄像头信号同步喂给 WakeGate。"""

    def __init__(self, bus: EventBus, cam: CameraTracker,
                 recorder: SampleRecorder, device: Optional[int]):
        self.bus = bus
        self.cam = cam
        self.recorder = recorder
        self.device = device
        self.audio = AudioStream(device=device)
        self.vad: Optional[SileroVAD] = None
        self.kws = None  # 现为 LoonaWakeWord (DTW)
        self.gate = WakeGate(WakeConfig())
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.wake_count = 0
        # 滚动缓冲: 最近 ~6 秒的 (pcm, vad, face, mouth) 用于 FP/FN 即时记录
        from collections import deque as _deque
        self._buf_lock = threading.Lock()
        self._buf: "_deque" = _deque(maxlen=6 * 1000 // 80)  # 6s @ 80ms/frame = 75 帧

    def start(self) -> None:
        self.bus.put("log", "加载 Silero VAD...")
        self.vad = SileroVAD()
        if LoonaWakeWord is not None:
            try:
                self.kws = LoonaWakeWord()
                n = self.kws.n_templates
                if n == 0:
                    self.bus.put("log", "⚠️ 尚未录制 露娜 模板, 路径 C 不可用")
                else:
                    self.bus.put("log", f"✅ DTW 唤醒词就绪 ({n} 个模板)")
            except Exception as e:
                self.bus.put("log", f"⚠️ wakeword 加载失败: {e}")
                self.kws = None
        self.audio.start()
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        self.bus.put("log", "✅ 持续监听已启动")

    def stop(self) -> None:
        self._stop_evt.set()
        self.audio.stop()
        if self._thread:
            self._thread.join(timeout=2.0)
        self.bus.put("log", "已停止")

    def _loop(self) -> None:
        publish_every = 2
        idx = 0
        while not self._stop_evt.is_set():
            try:
                pcm = self.audio.frames_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                vad_p = self.vad.process_chunk(pcm) if self.vad else 0.0
            except Exception:
                vad_p = 0.0
            # 硬能量闸 + RMS 增益:
            #   RMS < 0.030: VAD 置 0 (底噪幻觉)
            #   RMS ≥ 0.100: 强能量必视为 voice (救 VAD 对近场真说话响应欠佳, 如 142515)
            #   否则保持原 VAD 值
            try:
                pcm_rms = float(np.sqrt(np.mean((pcm.astype(np.float32) / 32768.0) ** 2)))
            except Exception:
                pcm_rms = 0.0
            if pcm_rms < 0.030:
                vad_p = 0.0
            elif pcm_rms >= 0.100:
                vad_p = max(vad_p, 0.5)
            face_p, _, _ = self.cam.get_signals()
            mouth_p = self.cam.get_mouth_motion()
            kws_hit = ""
            if self.kws is not None and self.kws.n_templates > 0:
                try:
                    hit, dist = self.kws.process_chunk(pcm)
                    if hit:
                        kws_hit = f"露娜(d={dist:.1f})"
                except Exception:
                    kws_hit = ""
            if kws_hit:
                self.bus.put("log", f"🔔 唤醒词命中: {kws_hit}")

            stats = self.gate.step(WakeSignals(
                vad_p=vad_p, face_p=face_p, mouth_p=mouth_p, kws_hit=kws_hit))
            self.recorder.feed(pcm, vad_p, face_p, mouth_p)

            # 滚动缓冲 (用于事后即时落盘 FP/FN 样本)
            with self._buf_lock:
                self._buf.append((pcm.copy(), float(vad_p), float(face_p),
                                  float(mouth_p), float(pcm_rms)))

            idx += 1
            if idx % publish_every == 0:
                try:
                    rms = float(np.sqrt(np.mean((pcm.astype(np.float32) / 32768.0) ** 2)))
                    mic = min(1.0, rms * 5.0)
                except Exception:
                    mic = 0.0
                self.bus.put("signals", {
                    "vad": vad_p, "face": face_p, "mouth": mouth_p, "mic": mic,
                    "voice_f": stats.voice_f, "face_f": stats.face_f,
                    "mouth_f": stats.mouth_f, "sync_f": stats.sync_f,
                    "sync_r": stats.sync_ratio,
                    "l_voice": stats.long_voice_f, "l_sync": stats.long_sync_f,
                    "r_voice": stats.recent_voice_f, "r_face": stats.recent_face_f,
                    "cooling": stats.cooling_down,
                })

            if stats.triggered:
                self.wake_count += 1
                self.bus.put("wake", {
                    "n": self.wake_count, "mode": stats.mode,
                    "kws": stats.kws_hit,
                    "voice_f": stats.voice_f, "mouth_f": stats.mouth_f,
                    "sync_f": stats.sync_f, "sync_r": stats.sync_ratio,
                    "l_voice": stats.long_voice_f, "l_sync": stats.long_sync_f,
                    "r_face": stats.recent_face_f,
                })

    def dump_recent(self, label: str, scenario: str) -> Optional[Path]:
        """把最近 ~6 秒缓冲落盘 (wav + jsonl), 用于 FP/FN 实时收集训练样本."""
        with self._buf_lock:
            snap = list(self._buf)
        if not snap:
            return None
        out_dir = SAMPLES_DIR / label
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        stem = f"{scenario}_{ts}"
        wav = out_dir / f"{stem}.wav"
        jsn = out_dir / f"{stem}.jsonl"
        import wave as _w
        audio = np.concatenate([x[0] for x in snap]).astype(np.int16)
        with _w.open(str(wav), "wb") as wf:
            wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(16000)
            wf.writeframes(audio.tobytes())
        import json as _j
        t0 = 0.0
        with jsn.open("w", encoding="utf-8") as fh:
            for i, (_pcm, v, f, m, rms) in enumerate(snap):
                fh.write(_j.dumps({
                    "t": round(i * 0.08, 3),
                    "vad": round(v, 3), "face": round(f, 3),
                    "mouth": round(m, 3), "rms": round(rms, 4),
                }) + "\n")
        return wav


class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("Loona 多模态同步唤醒")
        root.geometry("1200x780")

        self.bus = EventBus()
        self.cam: Optional[CameraTracker] = None
        self.worker: Optional[WakeWorker] = None
        self.recorder = SampleRecorder(SAMPLES_DIR)
        self._photo = None

        self._build_ui()
        self._refresh_devices()
        self._poll()
        if _HAS_CV:
            self._update_preview()

    # ---------- UI ----------
    def _build_ui(self) -> None:
        pad = {"padx": 8, "pady": 4}
        main = ttk.Frame(self.root); main.pack(fill="both", expand=True)
        left = ttk.Frame(main); left.pack(side="left", fill="both", expand=True)
        right = ttk.Frame(main, width=440); right.pack(side="right", fill="y")
        right.pack_propagate(False)

        # === 摄像头 ===
        camf = ttk.LabelFrame(right, text="摄像头")
        camf.pack(fill="x", padx=4, pady=4)
        ctl = ttk.Frame(camf); ctl.pack(fill="x", padx=4, pady=4)
        ttk.Label(ctl, text="索引:").pack(side="left")
        self.cam_idx = tk.IntVar(value=0)
        ttk.Spinbox(ctl, from_=0, to=5, width=4, textvariable=self.cam_idx).pack(side="left", padx=4)
        self.cam_btn = ttk.Button(ctl, text="📷 打开", command=self._toggle_cam)
        self.cam_btn.pack(side="left", padx=4)
        self.cam_canvas = tk.Label(camf, bg="#222", text="未开启", fg="#888",
                                    width=420, height=315)
        self.cam_canvas.pack(padx=4, pady=4)
        self.cam_status = tk.StringVar(value="face=- mouth=- fps=-")
        ttk.Label(camf, textvariable=self.cam_status, font=("Consolas", 10)).pack(anchor="w", padx=6)

        # === 录样例 (场景化) ===
        recf = ttk.LabelFrame(right, text="录样例 (按场景)")
        recf.pack(fill="both", expand=True, padx=4, pady=8)

        # 场景下拉 (急需场景加 🔴 前缀)
        top = ttk.Frame(recf); top.pack(fill="x", padx=4, pady=4)
        ttk.Label(top, text="场景:").pack(side="left")
        self._scn_labels = [
            ("🔴 急需 " if s.get("need") else "     ") + f"[{s['dir']:>18s}] {s['title']}"
            for s in SCENARIOS
        ]
        self.scn_var = tk.StringVar()
        self.scn_combo = ttk.Combobox(top, textvariable=self.scn_var,
                                      values=self._scn_labels, state="readonly")
        self.scn_combo.pack(side="left", fill="x", expand=True, padx=4)
        self.scn_combo.current(0)
        self.scn_combo.bind("<<ComboboxSelected>>", lambda *_: self._refresh_scenario_hint())

        # 急需场景横幅 (红色醒目)
        need_titles = [f"• {s['title']}" for s in SCENARIOS if s.get("need")]
        if need_titles:
            tk.Label(recf,
                     text=("🔴 MediaPipe 人脸检测器已升级 → 历史 face/mouth 数值失效, "
                           "下列含人脸场景需重录 (positive 全部 + negative_other 全部):\n  "
                           + "   ".join(need_titles)),
                     bg="#ffe6e6", fg="#c00", font=("Microsoft YaHei", 9, "bold"),
                     anchor="w", justify="left", wraplength=420,
                     padx=8, pady=4, relief="solid", bd=1).pack(fill="x", padx=6, pady=(2, 0))

        # 引导说明
        self.scn_group_var = tk.StringVar()
        tk.Label(recf, textvariable=self.scn_group_var, font=("Microsoft YaHei", 10, "bold"),
                 fg="#0a3d66", anchor="w").pack(fill="x", padx=6, pady=(4, 0))
        self.scn_hint = tk.Label(recf, text="", font=("Microsoft YaHei", 10),
                                 fg="#333", anchor="nw", justify="left",
                                 wraplength=400, bg="#f4f4e8", padx=8, pady=6,
                                 relief="solid", bd=1)
        self.scn_hint.pack(fill="x", padx=6, pady=4)

        # 时长 + 操作按钮
        row = ttk.Frame(recf); row.pack(fill="x", padx=6, pady=4)
        ttk.Label(row, text="时长:").pack(side="left")
        self.dur_var = tk.DoubleVar(value=5.0)
        self.dur_spin = ttk.Spinbox(row, from_=1.0, to=12.0, increment=0.5, width=6,
                                    textvariable=self.dur_var)
        self.dur_spin.pack(side="left", padx=4)
        ttk.Button(row, text="🔴 录制当前场景",
                   command=self._record_scenario).pack(side="left", padx=6)
        ttk.Button(row, text="🔄 重新加载 露娜 模板",
                   command=self._reload_wakeword).pack(side="right", padx=4)

        self.rec_status = tk.StringVar(value="待机")
        tk.Label(recf, textvariable=self.rec_status, fg="#0a3d66",
                 font=("Microsoft YaHei", 10, "bold")).pack(anchor="w", padx=8, pady=2)

        # 录完后统计
        self.rec_summary = tk.StringVar(value="")
        tk.Label(recf, textvariable=self.rec_summary, fg="#333",
                 font=("Consolas", 9), justify="left", anchor="w",
                 wraplength=400).pack(fill="x", padx=8, pady=(0, 6))

        self._refresh_scenario_hint()

        # === 麦克风 ===
        mf = ttk.LabelFrame(left, text="麦克风"); mf.pack(fill="x", **pad)
        ttk.Label(mf, text="设备:").grid(row=0, column=0, padx=6, pady=6)
        self.dev_var = tk.StringVar()
        self.dev_combo = ttk.Combobox(mf, textvariable=self.dev_var, state="readonly", width=55)
        self.dev_combo.grid(row=0, column=1, sticky="ew", padx=6, pady=6)
        ttk.Button(mf, text="刷新", width=6, command=self._refresh_devices).grid(row=0, column=2, padx=4)
        mf.columnconfigure(1, weight=1)

        # === 控制 ===
        cf = ttk.Frame(left); cf.pack(fill="x", **pad)
        self.start_btn = ttk.Button(cf, text="▶ 启动监听", command=self._on_start)
        self.start_btn.pack(side="left", padx=4)
        self.stop_btn = ttk.Button(cf, text="■ 停止", command=self._on_stop, state="disabled")
        self.stop_btn.pack(side="left", padx=4)
        self.beep_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(cf, text="🔊 唤醒时蜂鸣", variable=self.beep_var).pack(side="left", padx=12)
        ttk.Button(cf, text="清零", width=6, command=self._reset_count).pack(side="right", padx=4)

        # === 唤醒次数大横幅 ===
        bf = tk.Frame(left, bg="#1a1a1a", height=90)
        bf.pack(fill="x", padx=8, pady=6)
        bf.pack_propagate(False)
        self.wake_banner = tk.Label(
            bf, text="待  机", bg="#1a1a1a", fg="#666",
            font=("Microsoft YaHei", 28, "bold")
        )
        self.wake_banner.pack(side="left", padx=20, pady=8)
        self.wake_count_var = tk.StringVar(value="0")
        self.wake_count_lbl = tk.Label(
            bf, textvariable=self.wake_count_var, bg="#1a1a1a", fg="#ffaa33",
            font=("Consolas", 56, "bold"), width=4
        )
        self.wake_count_lbl.pack(side="right", padx=20)
        tk.Label(bf, text="唤醒次数", bg="#1a1a1a", fg="#888",
                 font=("Microsoft YaHei", 11)).pack(side="right")
        self._banner_flash_id: Optional[str] = None

        # === 测试反馈按钮 (任意时刻点击都会立刻保存最近 6s 缓冲到对应目录) ===
        fb = tk.Frame(left, bg="#222"); fb.pack(fill="x", padx=8, pady=(0, 4))
        tk.Label(fb, text="测试反馈:", bg="#222", fg="#ccc",
                 font=("Microsoft YaHei", 10, "bold")).pack(side="left", padx=8, pady=4)
        self.fb_correct = tk.IntVar(value=0)   # 该唤醒&唤醒了 + 不该&没唤醒
        self.fb_miss = tk.IntVar(value=0)      # 该唤醒但没唤醒
        self.fb_false = tk.IntVar(value=0)     # 不该但唤醒了
        tk.Button(fb, text="✅ 识别 (该唤醒)", bg="#1e6e1e", fg="white",
                  font=("Microsoft YaHei", 10, "bold"), bd=0, padx=8, pady=4,
                  command=lambda: self._feedback("should_wake")
                  ).pack(side="left", padx=2)
        tk.Button(fb, text="❌ 不识别 (没唤醒)", bg="#7a1e1e", fg="white",
                  font=("Microsoft YaHei", 10, "bold"), bd=0, padx=8, pady=4,
                  command=lambda: self._feedback("should_not_wake")
                  ).pack(side="left", padx=2)
        tk.Button(fb, text="🚨 误唤醒(立即记录)", bg="#aa2222", fg="white",
                  font=("Microsoft YaHei", 10, "bold"), bd=0, padx=8, pady=4,
                  command=self._mark_false_wake
                  ).pack(side="left", padx=2)
        self.fb_status = tk.StringVar(value="✓ 正确:0  | ⚠ 漏唤醒:0  | ✗ 误唤醒:0")
        tk.Label(fb, textvariable=self.fb_status, bg="#222", fg="#ffaa33",
                 font=("Consolas", 11, "bold")).pack(side="right", padx=10)
        self._last_wake_ts: float = 0.0
        self._fb_log_path = SAMPLES_DIR / "feedback.jsonl"

        # === 窗口统计 ===
        wf = ttk.LabelFrame(left, text="同步窗口"); wf.pack(fill="x", **pad)
        self.short_var = tk.StringVar(value="短窗 (~480ms): -")
        self.long_var = tk.StringVar(value="长窗 (~2.24s): -")
        tk.Label(wf, textvariable=self.short_var, font=("Consolas", 11),
                 fg="#0a3d66", anchor="w").pack(fill="x", padx=8, pady=2)
        tk.Label(wf, textvariable=self.long_var, font=("Consolas", 11),
                 fg="#5a3d66", anchor="w").pack(fill="x", padx=8, pady=2)
        self.cool_var = tk.StringVar(value="")
        tk.Label(wf, textvariable=self.cool_var, font=("Consolas", 10), fg="#888").pack(anchor="w", padx=8)

        # === 日志 ===
        lf = ttk.LabelFrame(left, text="事件日志"); lf.pack(fill="both", expand=True, **pad)
        self.log = scrolledtext.ScrolledText(lf, height=14, font=("Consolas", 10),
                                              bg="#1e1e1e", fg="#d4d4d4",
                                              insertbackground="#d4d4d4")
        self.log.pack(fill="both", expand=True, padx=4, pady=4)
        self.log.tag_config("wake", foreground="#00ff88", font=("Consolas", 10, "bold"))
        self.log.tag_config("info", foreground="#9cdcfe")
        self.log.tag_config("warn", foreground="#ffcc66")
        self.log.tag_config("err", foreground="#ff5555")

    # ---------- 设备 ----------
    def _refresh_devices(self) -> None:
        devs = sd.query_devices()
        items, self._dev_idx = [], []
        try:
            default_in = sd.default.device[0]
        except Exception:
            default_in = -1
        cur = 0
        for i, d in enumerate(devs):
            if d["max_input_channels"] > 0:
                star = " *默认" if i == default_in else ""
                items.append(f"[{i}] {d['name']}{star}")
                self._dev_idx.append(i)
                if i == default_in:
                    cur = len(items) - 1
        self.dev_combo["values"] = items
        if items:
            self.dev_combo.current(cur)

    def _selected_device(self) -> Optional[int]:
        idx = self.dev_combo.current()
        if idx < 0:
            return None
        return self._dev_idx[idx]

    # ---------- 摄像头 ----------
    def _toggle_cam(self) -> None:
        if self.cam is None:
            if not _HAS_CV:
                self._log("缺少 opencv-python / Pillow", "err")
                return
            idx = int(self.cam_idx.get())
            self._log(f"打开摄像头 #{idx}...", "info")
            cam = CameraTracker(cam_index=idx)
            if not cam.start():
                self._log(f"摄像头 #{idx} 打开失败 (已尝试 index 0/1/2 × DSHOW/MSMF/ANY). "
                          f"检查: 是否被 Teams/微信/浏览器占用 / 隐私设置允许桌面应用 / 设备已启用",
                          "err")
                return
            self.cam = cam
            self.cam_btn.config(text="📷 关闭")
            actual_idx = getattr(cam, "cam_index", idx)
            backend = getattr(cam, "_backend_name", "?")
            self._log(f"✅ 摄像头已开启 (index={actual_idx}, backend={backend})", "info")
        else:
            self.cam.stop()
            self.cam = None
            self.cam_btn.config(text="📷 打开")
            self.cam_canvas.config(image="", text="未开启")
            self._photo = None
            self.cam_status.set("face=- mouth=- fps=-")

    def _update_preview(self) -> None:
        try:
            if self.cam is not None:
                frame = self.cam.get_frame_bgr()
                if frame is not None:
                    import cv2 as _cv
                    h, w = frame.shape[:2]
                    tw = 420
                    s = tw / w
                    new = (tw, int(h * s))
                    rgb = _cv.cvtColor(_cv.resize(frame, new), _cv.COLOR_BGR2RGB)
                    img = Image.fromarray(rgb)
                    self._photo = ImageTk.PhotoImage(img)
                    self.cam_canvas.config(image=self._photo, text="",
                                            width=new[0], height=new[1])
                    f, _, _ = self.cam.get_signals()
                    m = self.cam.get_mouth_motion()
                    self.cam_status.set(f"face={f:.2f}  mouth={m:.2f}  fps={self.cam.get_fps():4.1f}")
        except Exception as e:
            print("[preview]", e)
        self.root.after(50, self._update_preview)

    # ---------- 启动/停止 ----------
    def _on_start(self) -> None:
        if self.cam is None:
            self._log("请先打开摄像头", "warn"); return
        device = self._selected_device()
        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self._log("启动中...", "info")

        def _init():
            try:
                w = WakeWorker(self.bus, self.cam, self.recorder, device)
                w.start()
                self.worker = w
            except Exception as e:
                self.bus.put("error", f"启动失败: {e}")

        threading.Thread(target=_init, daemon=True).start()

    def _on_stop(self) -> None:
        if self.worker is not None:
            self.worker.stop()
            self.worker = None
        self.start_btn.config(state="normal")
        self.stop_btn.config(state="disabled")

    def _reset_count(self) -> None:
        if self.worker is not None:
            self.worker.wake_count = 0
        self.wake_count_var.set("0")
        self.wake_banner.config(text="待  机", fg="#666", bg="#1a1a1a")

    # ---------- 录样例 ----------
    def _current_scenario(self) -> Optional[dict]:
        idx = self.scn_combo.current()
        if idx < 0 or idx >= len(SCENARIOS):
            return None
        return SCENARIOS[idx]

    def _refresh_scenario_hint(self) -> None:
        s = self._current_scenario()
        if s is None:
            return
        self.scn_group_var.set(s["group"])
        self.scn_hint.config(text=f"{s['title']}\n\n{s['hint']}")
        self.dur_var.set(float(s["dur"]))

    def _record_scenario(self) -> None:
        if self.worker is None:
            self._log("请先启动监听", "warn"); return
        if self.recorder.is_active():
            self._log("已有录制在进行", "warn"); return
        s = self._current_scenario()
        if s is None:
            return
        try:
            dur = max(0.5, float(self.dur_var.get()))
        except Exception:
            dur = float(s["dur"])

        # 唤醒词模板走专属流程(倒计时 + 质量门 + 自动 reload)
        if s["dir"] == "wakeword":
            self._record_wakeword_scenario(s, dur); return

        wav, _ = self.recorder.start(s["dir"], duration_sec=dur, scenario=s["key"])
        self._log(f"🔴 [{s['dir']}/{s['key']}] {s['title']}  → {wav.name}  ({dur}s)", "info")
        self.rec_status.set(f"🔴 {s['title']}  …")
        self.rec_summary.set("")

        def _watch():
            t0 = time.time()
            while time.time() - t0 < dur + 0.6:
                if not self.recorder.is_active():
                    break
                time.sleep(0.1)
            self._summarize_last_sample(wav, s)
        threading.Thread(target=_watch, daemon=True).start()

    def _summarize_last_sample(self, wav: Path, scn: dict) -> None:
        """读取刚完成的 jsonl, 给出帧级统计帮助当场判断是否合格."""
        import json as _json
        jf = wav.with_suffix(".jsonl")
        if not jf.exists():
            self.rec_status.set("❌ 未写出文件"); return
        rows = [_json.loads(l) for l in jf.read_text(encoding="utf-8").splitlines() if l.strip()]
        if not rows:
            self.rec_status.set("❌ 无帧数据"); return
        peak = max(r.get("rms", 0.0) for r in rows)
        v = sum(1 for r in rows if r.get("rms", 0) >= 0.030 and r.get("vad", 0) >= 0.35)
        m = sum(1 for r in rows if r.get("mouth", 0) >= 0.28)
        f = sum(1 for r in rows if r.get("face", 0) >= 0.50)
        n = len(rows)

        # 回放一下当前引擎, 看是否触发
        fired, mode = self._replay_file(rows)

        expect_fire = scn["dir"] == "positive"
        ok = (fired == expect_fire)
        icon = "✅" if ok else "⚠️"
        summary = (
            f"peak_rms={peak:.3f}  voice={v}/{n}  mouth={m}/{n}  face={f}/{n}\n"
            f"引擎回放: {'触发' if fired else '未触发'}"
            f"{' (mode='+mode+')' if fired else ''}"
        )
        self.rec_status.set(f"{icon} {wav.name}  回放={'fire/'+mode if fired else 'no'}")
        self.rec_summary.set(summary)
        self.bus.put("log", f"{icon} 样例摘要: {summary.replace(chr(10), '  |  ')}")

    def _replay_file(self, rows: list) -> tuple[bool, str]:
        """用当前 WakeGate 配置把一条样例重新过一遍 (复刻 app_wake._loop 的 RMS 闸)."""
        try:
            from loona.wake import WakeConfig, WakeGate, WakeSignals
        except Exception:
            return False, ""
        g = WakeGate(WakeConfig())
        for r in rows:
            rms = float(r.get("rms", 0.0))
            v = float(r.get("vad", 0.0))
            if rms < 0.030:
                v = 0.0
            elif rms >= 0.100:
                v = max(v, 0.5)
            s = g.step(WakeSignals(vad_p=v, face_p=float(r.get("face", 0.0)),
                                   mouth_p=float(r.get("mouth", 0.0))))
            if s.triggered:
                return True, s.mode
        return False, ""

    def _record_wakeword_scenario(self, scn: dict, dur: float) -> None:
        """倒计时 → 录 → 质量门 → reload (用于 wakeword 模板)."""

        def _seq():
            for s in ("3", "2", "1", "🔴 说 露娜"):
                self.rec_status.set(s)
                time.sleep(0.5)
            wav, _ = self.recorder.start(scn["dir"], duration_sec=dur, scenario=scn["key"])
            self.bus.put("log", f"🔴 录模板 [{scn['key']}] → {wav.name}")
            t0 = time.time()
            while time.time() - t0 < dur + 0.6:
                if not self.recorder.is_active(): break
                time.sleep(0.1)
            try:
                import wave as _w
                import numpy as _np
                from loona.wakeword import template_quality
                with _w.open(str(wav), "rb") as wf:
                    pcm = _np.frombuffer(wf.readframes(wf.getnframes()), dtype=_np.int16)
                ok, reason, nf = template_quality(pcm)
            except Exception as e:
                ok, reason, nf = False, f"读取失败: {e}", 0
            if not ok:
                try:
                    wav.unlink(missing_ok=True)
                    wav.with_suffix(".jsonl").unlink(missing_ok=True)
                except Exception:
                    pass
                self.rec_status.set(f"❌ 模板不合格: {reason}")
                self.bus.put("log", f"❌ 模板丢弃: {reason}. 请贴近麦克风重录")
                return
            self.rec_status.set(f"✅ OK ({nf}帧, ~{nf*10}ms)")
            self.bus.put("log", f"✅ 模板合格 {wav.name} ({nf}帧)")
            self._reload_wakeword()

        threading.Thread(target=_seq, daemon=True).start()

    def _reload_wakeword(self) -> None:
        if self.worker is None or self.worker.kws is None:
            self._log("唤醒词模块未加载", "warn"); return
        n = self.worker.kws.reload_templates()
        th = self.worker.kws.threshold
        self._log(f"🔄 已加载 {n} 个唤醒词模板, 自适应阈值 = {th:.2f}", "info")

    # ---------- 事件 ----------
    def _poll(self) -> None:
        for ev in self.bus.drain(200):
            kind, p = ev.kind, ev.payload
            if kind == "log":
                self._log(str(p), "info")
            elif kind == "error":
                self._log(str(p), "err")
            elif kind == "signals":
                self._update_signals(p)
            elif kind == "wake":
                self._on_wake(p)
        self.root.after(50, self._poll)

    def _update_signals(self, p: dict) -> None:
        self.short_var.set(
            f"短窗  voice={p['voice_f']:>2}/6  face={p['face_f']:>2}/6  "
            f"mouth={p['mouth_f']:>2}/6  sync={p['sync_f']:>2}  "
            f"ratio={p['sync_r']*100:5.1f}%"
        )
        self.long_var.set(
            f"长窗  voice={p['l_voice']:>2}/28  sync={p['l_sync']:>2}/28  "
            f"近静音={p['r_voice']:>2}/4  近face={p['r_face']:>2}/6"
        )
        self.cool_var.set("⏳ 冷却中…" if p.get("cooling") else "")

    def _on_wake(self, p: dict) -> None:
        n = p["n"]
        self.wake_count_var.set(str(n))
        self._last_wake_ts = time.time()
        if p["mode"] in ("A", "C"):
            if p["mode"] == "C":
                tag = f"[唤醒·关键词:{p.get('kws','')}]"
            else:
                tag = "[唤醒·同步]"
            detail = (f"voice={p['voice_f']}/6  mouth={p['mouth_f']}/6  "
                      f"sync={p['sync_f']}  ratio={p['sync_r']*100:.0f}%")
        else:
            tag = "[等待·后置注视]"
            detail = (f"long_voice={p['l_voice']}/28  long_sync={p['l_sync']}/28  "
                      f"近face={p['r_face']}/6")
        self._log(f"🔔 第 {n} 次唤醒 {tag}  {detail}", "wake")
        self._flash_banner(p["mode"])
        if self.beep_var.get():
            threading.Thread(target=self._beep_burst, daemon=True).start()

    def _flash_banner(self, mode: str) -> None:
        if self._banner_flash_id is not None:
            try: self.root.after_cancel(self._banner_flash_id)
            except Exception: pass
            self._banner_flash_id = None
        if mode in ("A", "C"):
            text, bright = "唤  醒 !", "#00ff88"
        else:
            text, bright = "唤 醒 (等待)", "#33ccff"
        # 闪烁序列: 亢 -> 黑 -> 亢 -> 黑 -> 亢 -> 恢复
        seq = [(bright, "#000", 0),
               ("#666", "#1a1a1a", 80),
               (bright, "#000", 160),
               ("#666", "#1a1a1a", 240),
               (bright, "#000", 320),
               ("#aaa", "#222", 1200)]
        for fg, bg, delay in seq:
            self._banner_flash_id = self.root.after(
                delay, lambda f=fg, b=bg, t=text: self.wake_banner.config(text=t, fg=f, bg=b)
            )
        # 计数牌同步高亮
        self.wake_count_lbl.config(fg="#00ff88")
        self.root.after(1200, lambda: self.wake_count_lbl.config(fg="#ffaa33"))

    def _beep_burst(self) -> None:
        try:
            for f in (1200, 1500, 1800):
                winsound.Beep(f, 90)
        except Exception:
            pass

    def _feedback(self, kind: str) -> None:
        """用户标注本轮意图. kind ∈ {should_wake, should_not_wake}.
        与最近 3 秒内是否真的触发对照, 分类为 TP/FN/FP/TN.
        无论分类如何, 都会立即把最近 6s 缓冲落盘到对应训练目录, 不依赖窗口期.
        """
        now = time.time()
        recent_wake = (now - self._last_wake_ts) < 3.0
        if kind == "should_wake":
            cls = "TP" if recent_wake else "FN"
            # 该唤醒的场景永远是正样本 (无论是否真触发, 都是有用的训练数据)
            target_label, scenario = "positive", ("realtime" if recent_wake else "missed_realtime")
        else:
            cls = "FP" if recent_wake else "TN"
            # 不该唤醒的场景: 误触发→negative_fp; 静默正确→negative_in_view
            target_label, scenario = (("negative_fp", "fp_realtime")
                                      if recent_wake
                                      else ("negative_in_view", "tn_realtime"))
        if cls == "TP" or cls == "TN":
            self.fb_correct.set(self.fb_correct.get() + 1)
            self._log(f"✅ 反馈 [{cls}] 正确  (期望:{kind}, 实际:{'唤醒' if recent_wake else '静默'})", "wake")
        elif cls == "FN":
            self.fb_miss.set(self.fb_miss.get() + 1)
            self._log(f"⚠️ 反馈 [FN] 漏唤醒  (该唤醒但没触发)", "warn")
        else:
            self.fb_false.set(self.fb_false.get() + 1)
            self._log(f"❌ 反馈 [FP] 误唤醒  (不该但触发了)", "err")
        self._update_fb_status()
        # 立即落盘样本 (随时保存状态)
        wav = None
        if self.worker is not None:
            try:
                wav = self.worker.dump_recent(target_label, scenario)
                if wav:
                    self._log(f"💾 已保存 {target_label}/{wav.name}", "info")
            except Exception as e:
                self._log(f"样本落盘失败: {e}", "err")
        # 持久化反馈日志, 后续可分析
        try:
            import json as _j
            with self._fb_log_path.open("a", encoding="utf-8") as fh:
                fh.write(_j.dumps({
                    "ts": now, "label": kind, "fired": recent_wake, "cls": cls,
                    "since_wake_s": now - self._last_wake_ts if self._last_wake_ts else None,
                    "saved_to": f"{target_label}/{wav.name}" if wav else None,
                }) + "\n")
        except Exception as e:
            self._log(f"反馈写入失败: {e}", "err")

    def _mark_false_wake(self) -> None:
        """专属误唤醒按钮: 不依赖任何窗口判定, 立即记录最近 6s 缓冲为 negative_fp 样本."""
        if self.worker is None:
            self._log("未启动监听, 无法记录", "warn"); return
        self.fb_false.set(self.fb_false.get() + 1)
        wav = self.worker.dump_recent("negative_fp", "fp_realtime")
        if wav:
            self._log(f"🚨 误唤醒已记录: {wav.name} (已加入 negative_fp/, 下次训练自动纳入)", "err")
        else:
            self._log("🚨 误唤醒计数+1 (缓冲为空, 未落盘)", "err")
        self._update_fb_status()
        self._write_fb_log("explicit_false_wake", True, "FP",
                           saved_to=f"negative_fp/{wav.name}" if wav else None)

    def _update_fb_status(self) -> None:
        c, m, f = self.fb_correct.get(), self.fb_miss.get(), self.fb_false.get()
        total = c + m + f
        acc = f"  acc={c/max(total,1)*100:.0f}%" if total else ""
        self.fb_status.set(f"✓ 正确:{c}  | ⚠ 漏唤醒:{m}  | ✗ 误唤醒:{f}{acc}")

    def _write_fb_log(self, label: str, fired: bool, cls: str,
                       saved_to: Optional[str] = None) -> None:
        try:
            import json as _j
            with self._fb_log_path.open("a", encoding="utf-8") as fh:
                fh.write(_j.dumps({
                    "ts": time.time(), "label": label,
                    "fired": fired, "cls": cls, "since_wake_s": None,
                    "saved_to": saved_to,
                }) + "\n")
        except Exception:
            pass

    def _log(self, msg: str, tag: str = "info") -> None:
        ts = time.strftime("%H:%M:%S")
        self.log.insert("end", f"[{ts}] {msg}\n", tag)
        self.log.see("end")


def main() -> None:
    root = tk.Tk()
    app = App(root)
    # 自动打开摄像头并启动监听 (UI 渲染完后异步触发)
    def _autostart():
        try:
            if app.cam is None:
                app._toggle_cam()
            if app.cam is not None and app.worker is None:
                app._on_start()
        except Exception as e:
            app._log(f"自动启动失败: {e}", "err")
    root.after(400, _autostart)
    root.mainloop()


if __name__ == "__main__":
    main()
