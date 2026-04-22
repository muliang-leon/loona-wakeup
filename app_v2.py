"""Loona 语音交互 v2 调试 GUI。

特点：
- 一直监听，无须点"开始/停止录音"
- 实时显示意图分数（VAD/KWS/朝向/噪声 各分量）
- 当前状态可视化（IDLE/LISTEN/CAPTURE/THINK/SPEAK）
- ASR partial / final 实时显示
- 用滑块模拟「用户朝向 Loona」「环境噪声」「距离」（替代未对接的视觉模块）
- TTS 句子按句出现在日志里
"""
from __future__ import annotations

import time
import tkinter as tk
from tkinter import ttk, scrolledtext
from typing import Optional

import sounddevice as sd

from loona.events import EventBus
from loona.state_machine import DialogStateMachine, DialogConfig
from loona.camera import CameraTracker

try:
    import cv2  # noqa: F401
    from PIL import Image, ImageTk
    _HAS_CV = True
except Exception:
    _HAS_CV = False


class AppV2:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("Loona 语音交互 v2 - 持续监听 / 多模态意图")
        root.geometry("1380x820")

        self.bus = EventBus()
        self.sm: Optional[DialogStateMachine] = None
        self.cam: Optional[CameraTracker] = None
        self._photo = None  # keep ref to avoid GC

        # 模拟视觉信号（当摄像头不可用时回退）
        self.face_var = tk.DoubleVar(value=0.7)
        self.dist_var = tk.DoubleVar(value=0.6)
        self.noise_var = tk.DoubleVar(value=0.0)
        self.use_cam_var = tk.BooleanVar(value=True)
        self.no_wakeword_var = tk.BooleanVar(value=False)  # 默认仍用唤醒词

        # 唤醒计数
        self.wake_count = 0
        self.wake_count_var = tk.StringVar(value="唤醒次数: 0")
        self._last_state = "IDLE"

        self._build_ui()
        self._poll()
        if _HAS_CV:
            self._update_camera_preview()

    def _face_provider(self):
        # 优先用摄像头实测；失败/关闭则回退到滑块
        if self.use_cam_var.get() and self.cam is not None:
            f, d, n = self.cam.get_signals()
            mm = self.cam.get_mouth_motion()
            return f, d, float(self.noise_var.get()), float(mm)
        return (float(self.face_var.get()), float(self.dist_var.get()),
                float(self.noise_var.get()), 0.0)

    def _build_ui(self):
        pad = {"padx": 8, "pady": 4}

        # 左右分栏
        main = ttk.Frame(self.root)
        main.pack(fill="both", expand=True)
        left = ttk.Frame(main)
        left.pack(side="left", fill="both", expand=True)
        right = ttk.Frame(main, width=420)
        right.pack(side="right", fill="y", padx=6, pady=6)
        right.pack_propagate(False)

        # ===== 右侧：摄像头预览 =====
        camf = ttk.LabelFrame(right, text="摄像头追踪")
        camf.pack(fill="both", expand=False, padx=4, pady=4)
        cam_ctl = ttk.Frame(camf)
        cam_ctl.pack(fill="x", padx=4, pady=4)
        ttk.Label(cam_ctl, text="索引:").pack(side="left")
        self.cam_idx_var = tk.IntVar(value=0)
        ttk.Spinbox(cam_ctl, from_=0, to=5, width=4,
                    textvariable=self.cam_idx_var).pack(side="left", padx=4)
        self.cam_btn = ttk.Button(cam_ctl, text="📷 打开", command=self._toggle_camera)
        self.cam_btn.pack(side="left", padx=4)
        ttk.Checkbutton(cam_ctl, text="用摄像头驱动 face/dist",
                        variable=self.use_cam_var).pack(side="left", padx=6)

        cam_ctl2 = ttk.Frame(camf)
        cam_ctl2.pack(fill="x", padx=4, pady=2)
        ttk.Checkbutton(cam_ctl2,
                        text="🔕 无唤醒词模式（看人张嘴即听）",
                        variable=self.no_wakeword_var).pack(side="left", padx=4)

        self.cam_canvas = tk.Label(camf, bg="#222", text="摄像头未开启",
                                   fg="#888", width=400, height=300)
        self.cam_canvas.pack(padx=4, pady=4)

        cam_info = ttk.Frame(camf)
        cam_info.pack(fill="x", padx=4, pady=2)
        self.cam_status_var = tk.StringVar(value="face=- dist=- fps=-")
        ttk.Label(cam_info, textvariable=self.cam_status_var,
                  font=("Consolas", 10)).pack(side="left")

        # ===== 左侧上：设备 =====
        top = ttk.LabelFrame(left, text="麦克风设备")
        top.pack(fill="x", **pad)
        ttk.Label(top, text="麦克风:").grid(row=0, column=0, padx=6, pady=6)
        self.device_var = tk.StringVar()
        self.device_combo = ttk.Combobox(top, textvariable=self.device_var,
                                          state="readonly", width=55)
        self.device_combo.grid(row=0, column=1, sticky="ew", padx=6, pady=6)
        ttk.Button(top, text="刷新", command=self._refresh_devices, width=6)\
            .grid(row=0, column=2, padx=4)
        top.columnconfigure(1, weight=1)
        self._refresh_devices()

        # ===== 模拟视觉滑块（fallback） =====
        sim = ttk.LabelFrame(left, text="多模态信号（摄像头不可用时回退到滑块）")
        sim.pack(fill="x", **pad)
        self._make_slider(sim, 0, "用户朝向 (0~1)", self.face_var, 0.0, 1.0, 0.01,
                          "1.0 = 正对，0 = 完全没看")
        self._make_slider(sim, 1, "距离 (米)", self.dist_var, 0.2, 4.0, 0.1,
                          ">1.5m 开始衰减")
        self._make_slider(sim, 2, "背景噪声 (0~1)", self.noise_var, 0.0, 1.0, 0.01,
                          "电视/远处人声 → 抑制触发")

        # ===== 控制 =====
        ctl = ttk.Frame(left)
        ctl.pack(fill="x", **pad)
        self.start_btn = ttk.Button(ctl, text="▶ 启动持续监听", command=self._on_start)
        self.start_btn.pack(side="left", padx=4)
        self.stop_btn = ttk.Button(ctl, text="■ 停止", command=self._on_stop, state="disabled")
        self.stop_btn.pack(side="left", padx=4)
        self.talk_btn = ttk.Button(ctl, text="🎤 手动说话",
                                   command=self._force_capture, state="disabled")
        self.talk_btn.pack(side="left", padx=4)

        self.state_var = tk.StringVar(value="● 未启动")
        ttk.Label(ctl, textvariable=self.state_var,
                  font=("Microsoft YaHei", 11, "bold")).pack(side="right", padx=12)

        ttk.Button(ctl, text="清零", width=6,
                   command=self._reset_wake_count).pack(side="right", padx=4)
        tk.Label(ctl, textvariable=self.wake_count_var,
                 font=("Microsoft YaHei", 11, "bold"),
                 fg="#cc6600").pack(side="right", padx=8)

        # ===== 分数条 =====
        scoref = ttk.LabelFrame(left, text="实时信号")
        scoref.pack(fill="x", **pad)
        self.bars: dict[str, ttk.Progressbar] = {}
        self.bar_labels: dict[str, tk.Label] = {}
        # 额外加一个“mic”音量条（从音频回调计算 RMS）
        for i, name in enumerate(["mic", "intent", "vad", "kws", "face", "mouth", "noise", "lip"]):
            ttk.Label(scoref, text=name, width=8).grid(row=i, column=0, sticky="w", padx=6, pady=2)
            bar = ttk.Progressbar(scoref, mode="determinate", maximum=100)
            bar.grid(row=i, column=1, sticky="ew", padx=6, pady=2)
            lbl = tk.Label(scoref, text="0.000", width=8, anchor="e", font=("Consolas", 10))
            lbl.grid(row=i, column=2, padx=6)
            self.bars[name] = bar
            self.bar_labels[name] = lbl
        scoref.columnconfigure(1, weight=1)

        # ===== ASR 大字显示 =====
        textf = ttk.LabelFrame(left, text="🎙️ 语音转文字")
        textf.pack(fill="x", **pad)
        ttk.Label(textf, text="正在识别:", width=10,
                  foreground="#666").grid(row=0, column=0, sticky="nw", padx=6, pady=4)
        self.partial_var = tk.StringVar(value="")
        tk.Label(textf, textvariable=self.partial_var, fg="#888",
                 font=("Microsoft YaHei", 14), wraplength=600,
                 anchor="w", justify="left").grid(row=0, column=1, sticky="ew",
                                                  padx=6, pady=4)
        ttk.Label(textf, text="本轮文本:", width=10,
                  foreground="#666").grid(row=1, column=0, sticky="nw", padx=6, pady=4)
        self.final_var = tk.StringVar(value="")
        tk.Label(textf, textvariable=self.final_var, fg="#0066cc",
                 font=("Microsoft YaHei", 16, "bold"), wraplength=600,
                 anchor="w", justify="left").grid(row=1, column=1, sticky="ew",
                                                  padx=6, pady=4)
        textf.columnconfigure(1, weight=1)

        # ===== 识别记录 =====
        chatf = ttk.LabelFrame(left, text="📝 识别记录")
        chatf.pack(fill="both", expand=True, **pad)
        chat_top = ttk.Frame(chatf)
        chat_top.pack(fill="x", padx=4, pady=2)
        ttk.Button(chat_top, text="导出文本", width=10,
                   command=self._export_chat).pack(side="right", padx=2)
        ttk.Button(chat_top, text="清空记录", width=10,
                   command=self._clear_chat).pack(side="right", padx=2)
        self.chat = scrolledtext.ScrolledText(chatf, height=10,
                                              font=("Microsoft YaHei", 12),
                                              bg="#f7f7f7", fg="#222",
                                              wrap="word")
        self.chat.pack(fill="both", expand=True, padx=4, pady=4)
        self.chat.tag_config("user_name", foreground="#0066cc",
                             font=("Microsoft YaHei", 11, "bold"))
        self.chat.tag_config("user_text", foreground="#0a3d66",
                             font=("Microsoft YaHei", 12))
        self.chat.tag_config("sys", foreground="#888",
                             font=("Microsoft YaHei", 10, "italic"))
        self.chat.config(state="disabled")
        self._last_chat_user_index: str | None = None  # 保留以支持补充合并替换

        # ===== 日志 =====
        logf = ttk.LabelFrame(left, text="事件日志")
        logf.pack(fill="both", expand=True, **pad)
        self.log = scrolledtext.ScrolledText(logf, height=10,
                                              font=("Consolas", 10),
                                              bg="#1e1e1e", fg="#d4d4d4",
                                              insertbackground="#d4d4d4")
        self.log.pack(fill="both", expand=True, padx=4, pady=4)
        self.log.tag_config("state", foreground="#ffcc66", font=("Consolas", 10, "bold"))
        self.log.tag_config("speak", foreground="#00ff88", font=("Consolas", 10, "bold"))
        self.log.tag_config("err", foreground="#ff5555")
        self.log.tag_config("info", foreground="#9cdcfe")

    def _make_slider(self, parent, row, label, var, frm, to, step, hint):
        ttk.Label(parent, text=label, width=22).grid(row=row, column=0, sticky="w", padx=6, pady=4)
        s = ttk.Scale(parent, from_=frm, to=to, orient="horizontal", variable=var)
        s.grid(row=row, column=1, sticky="ew", padx=6, pady=4)
        val_lbl = ttk.Label(parent, width=6)
        val_lbl.grid(row=row, column=2, padx=4)
        ttk.Label(parent, text=hint, foreground="gray").grid(row=row, column=3, sticky="w", padx=6)

        def _u(*_):
            v = var.get()
            val_lbl.config(text=f"{v:.2f}")
        var.trace_add("write", _u)
        _u()
        parent.columnconfigure(1, weight=1)

    def _refresh_devices(self):
        devs = sd.query_devices()
        items = []
        self._dev_idx: list[int] = []
        default_in = sd.default.device[0]
        cur = 0
        for i, d in enumerate(devs):
            if d["max_input_channels"] > 0:
                star = " *默认" if i == default_in else ""
                items.append(f"[{i}] {d['name']}{star}")
                self._dev_idx.append(i)
                if i == default_in:
                    cur = len(items) - 1
        self.device_combo["values"] = items
        if items:
            self.device_combo.current(cur)

    def _selected_device(self):
        idx = self.device_combo.current()
        if idx < 0:
            return None
        return self._dev_idx[idx]

    # ----- 控制 -----
    def _on_start(self):
        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.state_var.set("● 准备中...")
        self._log("开始初始化（首次需要下载 Vosk 模型 ~50MB，可能要 1-3 分钟）...", "info")

        device = self._selected_device()

        import threading
        def _init():
            # 1. 确保 Vosk 模型就绪（耗时操作，必须在后台）
            try:
                import dialog as _d
                if not _d.is_vosk_ready():
                    self.bus.put("log", "Vosk 模型未就绪，开始下载...")
                    ok = _d.download_vosk_model(
                        progress_cb=lambda m: self.bus.put("log", m)
                    )
                    if not ok or not _d.is_vosk_ready():
                        self.bus.put("error", "Vosk 模型下载失败；请手动放置到 models/vosk-model-small-cn-0.22/")
                        self.bus.put("ready", False)
                        return
                    self.bus.put("log", "✅ Vosk 模型已就绪")
                else:
                    self.bus.put("log", "Vosk 模型已存在")
            except Exception as e:
                self.bus.put("error", f"模型检查失败: {e}")
                self.bus.put("ready", False)
                return

            # 2. 初始化引擎
            try:
                from loona.intent import IntentConfig
                no_wake = bool(self.no_wakeword_var.get())
                if no_wake:
                    # 无唤醒词：必须 看着 + 嘴在动 + 在说话 三方共谋
                    intent_cfg = IntentConfig(
                        w_vad=0.30, w_kws=0.0,
                        w_face=0.35, w_mouth=0.45,
                        w_noise=0.55,
                        enter_threshold=0.62,
                        enter_hold_ms=350,
                        cooldown_ms=1800,
                    )
                    cfg = DialogConfig(intent=intent_cfg,
                                       use_kws=False, use_wake_word=False)
                    self.bus.put("log", "🔕 启用无唤醒词模式（face+mouth+VAD 触发）")
                else:
                    cfg = DialogConfig()

                sm = DialogStateMachine(
                    bus=self.bus,
                    device=device,
                    cfg=cfg,
                    face_provider=self._face_provider,
                )
                sm.start()
                self.sm = sm
                # 把摄像头嘴部运动接到 LipSync
                if self.cam is not None:
                    self.cam.set_mouth_listener(sm.lipsync.push_mouth)
                self.bus.put("ready", True)
            except Exception as e:
                self.bus.put("error", f"启动引擎失败: {e}")
                self.bus.put("ready", False)

        threading.Thread(target=_init, daemon=True).start()

    def _on_stop(self):
        if self.sm is not None:
            self.sm.stop()
            self.sm = None
        self.start_btn.config(state="normal")
        self.stop_btn.config(state="disabled")
        self.talk_btn.config(state="disabled")
        self.state_var.set("● 已停止")

    # ----- 摄像头 -----
    def _toggle_camera(self):
        if self.cam is None:
            if not _HAS_CV:
                self._log("缺少 opencv-python / Pillow，请 pip install opencv-python pillow", "err")
                return
            idx = int(self.cam_idx_var.get())
            self._log(f"打开摄像头 #{idx}...", "info")
            cam = CameraTracker(cam_index=idx)
            ok = cam.start()
            if not ok:
                self._log(f"打开摄像头 #{idx} 失败", "err")
                return
            self.cam = cam
            self.cam_btn.config(text="📷 关闭")
            self._log("✅ 摄像头已开启", "info")
            # 若引擎已就绪，立即接入 LipSync
            if self.sm is not None:
                self.cam.set_mouth_listener(self.sm.lipsync.push_mouth)
        else:
            self.cam.stop()
            self.cam = None
            self.cam_btn.config(text="📷 打开")
            self.cam_canvas.config(image="", text="摄像头未开启")
            self._photo = None
            self.cam_status_var.set("face=- dist=- fps=-")
            self._log("摄像头已关闭", "info")

    def _update_camera_preview(self):
        try:
            if self.cam is not None:
                frame = self.cam.get_frame_bgr()
                if frame is not None:
                    # BGR → RGB → 等比缩放到 ~400 宽
                    import cv2 as _cv2
                    h, w = frame.shape[:2]
                    target_w = 400
                    scale = target_w / w
                    new_size = (target_w, int(h * scale))
                    frame_small = _cv2.resize(frame, new_size)
                    rgb = _cv2.cvtColor(frame_small, _cv2.COLOR_BGR2RGB)
                    img = Image.fromarray(rgb)
                    self._photo = ImageTk.PhotoImage(img)
                    self.cam_canvas.config(image=self._photo, text="", width=new_size[0],
                                           height=new_size[1])
                    f, d, _ = self.cam.get_signals()
                    mm = self.cam.get_mouth_motion()
                    lip = self.sm.lipsync.compute() if self.sm is not None else 0.0
                    self.cam_status_var.set(
                        f"face={f:.2f}  dist={d:.2f}m  mouth={mm:.2f}  "
                        f"lip-sync={lip:.2f}  fps={self.cam.get_fps():4.1f}"
                    )
        except Exception as e:
            print("[cam preview]", e)
        self.root.after(50, self._update_camera_preview)

    # ----- 事件循环 -----
    def _poll(self):
        events = self.bus.drain(500)
        for ev in events:
            self._handle_event(ev)
        self.root.after(50, self._poll)

    def _handle_event(self, ev):
        kind = ev.kind
        p = ev.payload
        if kind == "intent":
            self._set_bar("intent", p["score"])
            self._set_bar("vad", p["vad"])
            self._set_bar("kws", p["kws"])
            self._set_bar("face", p["face"])
            self._set_bar("noise", p["noise"])
            if "lip" in p:
                self._set_bar("lip", p["lip"])
            if "mouth" in p:
                self._set_bar("mouth", p["mouth"])
            if "mic" in p:
                self._set_bar("mic", p["mic"])
            # 每 ~1s 在日志打印一次 intent 数值，便于诊断为何没唤醒
            now = time.time()
            if now - getattr(self, "_last_intent_log", 0.0) > 1.0:
                self._last_intent_log = now
                self._log(
                    f"[INTENT] score={p['score']:.2f} vad={p['vad']:.2f} kws={p['kws']:.2f} "
                    f"face={p['face']:.2f} mouth={p.get('mouth',0):.2f} "
                    f"noise={p['noise']:.2f} mic={p.get('mic',0):.2f} state={p.get('state','?')}",
                    "info",
                )
        elif kind == "state":
            self._log(f"[STATE] {p['from']} → {p['to']}", "state")
            self.state_var.set(f"● {p['to']}")
            # 唤醒判定：从 IDLE/LISTEN 进入 CAPTURE 视为一次唤醒
            if p['to'] == "CAPTURE" and p['from'] != "CAPTURE":
                self.wake_count += 1
                self.wake_count_var.set(f"唤醒次数: {self.wake_count}")
                self._log(f"🔔 第 {self.wake_count} 次唤醒", "speak")
            self._last_state = p['to']
        elif kind == "partial":
            self.partial_var.set(p)
        elif kind == "final":
            self.final_var.set(p or "(空)")
            self.partial_var.set("")
        elif kind == "listening":
            # "在听"反馈：状态栏变绿 + 对话面板插入提示
            self.state_var.set("🔊 在听你说话……")
            self._append_chat("sys", "🔊 Loona 在听，请说话……")
        elif kind == "speak":
            self._log(f"🤖 {p}", "speak")
        elif kind == "turn":
            if isinstance(p, dict):
                self._append_chat(p.get("role", ""), p.get("text", ""),
                                  replace_last=bool(p.get("replace_last")))
            else:
                self._append_chat("", str(p))
        elif kind == "log":
            self._log(p, "info")
        elif kind == "error":
            self._log(f"[ERR] {p}", "err")
        elif kind == "ready":
            if p:
                self.state_var.set("● 监听中 (IDLE)")
                self.talk_btn.config(state="normal")
            else:
                self.state_var.set("● 启动失败")
                self.start_btn.config(state="normal")
                self.stop_btn.config(state="disabled")
                self.talk_btn.config(state="disabled")

    def _set_bar(self, name, v):
        if name in self.bars:
            self.bars[name]["value"] = float(v) * 100
            self.bar_labels[name].config(text=f"{float(v):.3f}")

    def _reset_wake_count(self):
        self.wake_count = 0
        self.wake_count_var.set("唤醒次数: 0")
        self._log("唤醒计数已清零", "info")

    def _force_capture(self):
        if self.sm is None:
            return
        self._log("🎤 手动触发语音捕获", "info")
        try:
            self.sm.force_capture()
        except Exception as e:
            self._log(f"手动触发失败: {e}", "err")

    def _append_chat(self, role: str, text: str, replace_last: bool = False):
        if not text:
            return
        ts = time.strftime("%H:%M:%S")
        self.chat.config(state="normal")
        if role == "user":
            if replace_last and self._last_chat_user_index is not None:
                # 删除上一条识别记录并重写（补充合并）
                self.chat.delete(self._last_chat_user_index, "end")
            start = self.chat.index("end-1c")
            self.chat.insert("end", f"[{ts}] ", "user_name")
            self.chat.insert("end", f"{text}\n", "user_text")
            self._last_chat_user_index = start
        else:
            self.chat.insert("end", f"[{ts}] {text}\n", "sys")
        self.chat.see("end")
        self.chat.config(state="disabled")

    def _clear_chat(self):
        self.chat.config(state="normal")
        self.chat.delete("1.0", "end")
        self.chat.config(state="disabled")
        self._last_chat_user_index = None
        if self.sm is not None:
            self.sm.history.clear()
        self._log("识别记录已清空", "info")

    def _export_chat(self):
        try:
            from tkinter import filedialog
            path = filedialog.asksaveasfilename(
                defaultextension=".txt",
                filetypes=[("Text", "*.txt")],
                initialfile=f"loona_recognized_{time.strftime('%Y%m%d_%H%M%S')}.txt",
            )
            if not path:
                return
            content = self.chat.get("1.0", "end")
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)
            self._log(f"✅ 已导出: {path}", "info")
        except Exception as e:
            self._log(f"导出失败: {e}", "err")

    def _log(self, msg: str, tag: str = "info"):
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        self.log.insert("end", line + "\n", tag)
        self.log.see("end")
        if int(self.log.index("end-1c").split(".")[0]) > 600:
            self.log.delete("1.0", "150.0")
        # 同时输出到终端和文件，便于离线诊断
        try:
            print(line, flush=True)
        except Exception:
            pass
        try:
            with open("logs/app_v2.log", "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except Exception:
            pass


def main():
    root = tk.Tk()
    try:
        style = ttk.Style()
        if "vista" in style.theme_names():
            style.theme_use("vista")
    except Exception:
        pass

    app = AppV2(root)

    def on_close():
        if app.sm is not None:
            app.sm.stop()
        if app.cam is not None:
            app.cam.stop()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)
    root.mainloop()


if __name__ == "__main__":
    main()
