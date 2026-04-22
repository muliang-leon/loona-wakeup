"""Loona 语音唤醒 - 图形界面工具

基于 Tkinter（Python 自带，无额外依赖），提供：
- 麦克风选择、唤醒词多选
- 实时阈值/连续帧/冷却时间调节
- 实时分数条形图、音量电平
- 启动/停止、唤醒事件日志
"""
from __future__ import annotations

import sys
import time
import queue
import threading
from datetime import datetime
from pathlib import Path

import yaml
import numpy as np
import sounddevice as sd
import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox

try:
    from openwakeword.model import Model
    import openwakeword
except Exception as e:
    print("openWakeWord import failed:", e)
    raise

import dialog as dialog_mod


# ---------- 配置 ----------
CONFIG_PATH = Path(__file__).parent / "config.yaml"
ALL_MODELS = ["alexa", "hey_mycroft", "hey_rhasspy"]  # 当前可用 onnx 模型
SAMPLE_RATE = 16000
CHUNK_SIZE = 1280  # 80ms @ 16kHz


def load_config() -> dict:
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def save_config(cfg: dict) -> None:
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)


# ---------- 后台音频/检测线程 ----------
class WakeWorker:
    def __init__(self, ui_queue: queue.Queue):
        self.ui_q = ui_queue
        self.audio_q: "queue.Queue[np.ndarray]" = queue.Queue()
        self.stream: sd.InputStream | None = None
        self.thread: threading.Thread | None = None
        self.running = False

        # 可热更新的参数
        self.threshold = 0.5
        self.trigger_frames = 2
        self.cooldown_sec = 2.0

        self.model: Model | None = None

    def start(self, device, models: list[str], threshold: float,
              trigger_frames: int, cooldown_sec: float) -> None:
        if self.running:
            return
        self.threshold = threshold
        self.trigger_frames = trigger_frames
        self.cooldown_sec = cooldown_sec

        self.ui_q.put(("log", f"正在加载模型: {models}"))
        self.model = Model(wakeword_models=models, inference_framework="onnx")
        self.ui_q.put(("models", list(self.model.models.keys())))

        def cb(indata, frames, time_info, status):
            if status:
                self.ui_q.put(("log", f"[音频警告] {status}"))
            pcm = (indata[:, 0] * 32767).astype(np.int16)
            # 音量给 UI 用
            rms = float(np.sqrt(np.mean(indata[:, 0].astype(np.float32) ** 2)))
            self.ui_q.put(("level", rms))
            self.audio_q.put(pcm)

        self.stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            blocksize=CHUNK_SIZE,
            channels=1,
            dtype="float32",
            device=device,
            callback=cb,
        )
        self.stream.start()
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        self.ui_q.put(("log", f"已启动监听  device={device}  threshold={threshold}"))
        self.ui_q.put(("status", "running"))

    def stop(self) -> None:
        if not self.running:
            return
        self.running = False
        if self.stream is not None:
            try:
                self.stream.stop(); self.stream.close()
            except Exception:
                pass
            self.stream = None
        # 清空队列
        while not self.audio_q.empty():
            try: self.audio_q.get_nowait()
            except queue.Empty: break
        self.ui_q.put(("log", "已停止监听"))
        self.ui_q.put(("status", "stopped"))

    def update_params(self, threshold: float, trigger_frames: int, cooldown_sec: float) -> None:
        self.threshold = threshold
        self.trigger_frames = trigger_frames
        self.cooldown_sec = cooldown_sec

    def _loop(self) -> None:
        above_count: dict[str, int] = {}
        last_trigger: dict[str, float] = {}
        while self.running:
            try:
                pcm = self.audio_q.get(timeout=0.2)
            except queue.Empty:
                continue
            if self.model is None:
                continue
            try:
                scores = self.model.predict(pcm)
            except Exception as e:
                self.ui_q.put(("log", f"[预测出错] {e}"))
                continue

            # 实时分数推给 UI
            self.ui_q.put(("scores", dict(scores)))

            now = time.time()
            for name, score in scores.items():
                if score >= self.threshold:
                    above_count[name] = above_count.get(name, 0) + 1
                else:
                    above_count[name] = 0

                if above_count[name] >= self.trigger_frames:
                    if now - last_trigger.get(name, 0) >= self.cooldown_sec:
                        ts = datetime.fromtimestamp(now).strftime("%H:%M:%S")
                        self.ui_q.put(("wake", (name, float(score), ts)))
                        last_trigger[name] = now
                    above_count[name] = 0


# ---------- GUI ----------
class WakeApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("Loona 语音唤醒 - 调试工具")
        root.geometry("780x680")
        root.minsize(700, 600)

        self.cfg = load_config()
        self.ui_q: queue.Queue = queue.Queue()
        self.worker = WakeWorker(self.ui_q)
        self.score_bars: dict[str, ttk.Progressbar] = {}
        self.score_labels: dict[str, tk.Label] = {}

        # 对话相关
        self.dialog_mgr = dialog_mod.DialogManager()
        self.in_dialog = False  # 防止重复触发

        self._build_ui()
        self._poll_queue()

    # ----- UI 布局 -----
    def _build_ui(self) -> None:
        pad = {"padx": 8, "pady": 4}

        # ==== 顶部：设备 + 唤醒词 ====
        top = ttk.LabelFrame(self.root, text="配置")
        top.pack(fill="x", **pad)

        # 麦克风
        ttk.Label(top, text="麦克风:").grid(row=0, column=0, sticky="w", padx=6, pady=6)
        self.device_var = tk.StringVar()
        self.device_combo = ttk.Combobox(top, textvariable=self.device_var,
                                         state="readonly", width=55)
        self.device_combo.grid(row=0, column=1, sticky="ew", padx=6, pady=6)
        ttk.Button(top, text="刷新", width=6, command=self._refresh_devices)\
            .grid(row=0, column=2, padx=4)

        # 唤醒词
        ttk.Label(top, text="唤醒词:").grid(row=1, column=0, sticky="w", padx=6, pady=6)
        kw_frame = ttk.Frame(top)
        kw_frame.grid(row=1, column=1, columnspan=2, sticky="w", padx=6, pady=6)
        self.kw_vars: dict[str, tk.BooleanVar] = {}
        saved = set((self.cfg.get("wakeword", {}) or {}).get("models", ["alexa"]))
        for i, name in enumerate(ALL_MODELS):
            v = tk.BooleanVar(value=(name in saved) or (not saved and i == 0))
            self.kw_vars[name] = v
            ttk.Checkbutton(kw_frame, text=name, variable=v).pack(side="left", padx=6)

        top.columnconfigure(1, weight=1)

        # ==== 中部：参数滑块 ====
        params = ttk.LabelFrame(self.root, text="参数（可在运行时实时调整）")
        params.pack(fill="x", **pad)

        wk = (self.cfg.get("wakeword", {}) or {})
        self.threshold_var = tk.DoubleVar(value=float(wk.get("threshold", 0.5)))
        self.trigger_var = tk.IntVar(value=int(wk.get("trigger_frames", 2)))
        self.cooldown_var = tk.DoubleVar(value=float(wk.get("cooldown_sec", 2.0)))

        self._make_slider(params, 0, "触发阈值", self.threshold_var, 0.05, 0.95, 0.01,
                          "误触多→调高(0.6~0.8) / 不灵→调低(0.3~0.4)")
        self._make_slider(params, 1, "连续帧数", self.trigger_var, 1, 6, 1,
                          "连续 N 帧高于阈值才触发，防瞬时误判")
        self._make_slider(params, 2, "冷却(秒)", self.cooldown_var, 0.5, 5.0, 0.1,
                          "触发后多久内不再重复触发")

        # 任意参数变化都热更新到 worker
        for v in (self.threshold_var, self.trigger_var, self.cooldown_var):
            v.trace_add("write", lambda *_: self._sync_params())

        # ==== 启动控制 + 状态 ====
        ctl = ttk.Frame(self.root)
        ctl.pack(fill="x", **pad)
        self.start_btn = ttk.Button(ctl, text="▶ 开始监听", command=self._on_start)
        self.start_btn.pack(side="left", padx=4)
        self.stop_btn = ttk.Button(ctl, text="■ 停止", command=self._on_stop, state="disabled")
        self.stop_btn.pack(side="left", padx=4)
        self.save_btn = ttk.Button(ctl, text="💾 保存配置", command=self._save)
        self.save_btn.pack(side="left", padx=4)

        self.dialog_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(ctl, text="💬 唤醒后对话", variable=self.dialog_var)\
            .pack(side="left", padx=12)

        self.status_var = tk.StringVar(value="● 已停止")
        ttk.Label(ctl, textvariable=self.status_var, foreground="gray")\
            .pack(side="right", padx=8)

        # ==== 实时分数 ====
        self.score_frame = ttk.LabelFrame(self.root, text="实时分数（开始监听后显示）")
        self.score_frame.pack(fill="x", **pad)
        self._init_score_bars(list(self.kw_vars.keys()))

        # ==== 音量条 ====
        lvl = ttk.Frame(self.root)
        lvl.pack(fill="x", **pad)
        ttk.Label(lvl, text="音量:", width=6).pack(side="left")
        self.level_bar = ttk.Progressbar(lvl, mode="determinate", maximum=100)
        self.level_bar.pack(side="left", fill="x", expand=True, padx=6)
        self.level_text = ttk.Label(lvl, text="0", width=6)
        self.level_text.pack(side="left")

        # ==== 日志 ====
        log_box = ttk.LabelFrame(self.root, text="事件日志")
        log_box.pack(fill="both", expand=True, **pad)
        self.log_text = scrolledtext.ScrolledText(log_box, height=10,
                                                   font=("Consolas", 10),
                                                   bg="#1e1e1e", fg="#d4d4d4",
                                                   insertbackground="#d4d4d4")
        self.log_text.pack(fill="both", expand=True, padx=4, pady=4)
        self.log_text.tag_config("wake", foreground="#00ff88", font=("Consolas", 10, "bold"))
        self.log_text.tag_config("info", foreground="#9cdcfe")
        self.log_text.tag_config("warn", foreground="#ffcc66")

        self._refresh_devices()

    def _make_slider(self, parent, row, label, var, frm, to, step, hint):
        ttk.Label(parent, text=label, width=10).grid(row=row, column=0, sticky="w", padx=6, pady=4)
        s = ttk.Scale(parent, from_=frm, to=to, orient="horizontal", variable=var)
        s.grid(row=row, column=1, sticky="ew", padx=6, pady=4)
        val_lbl = ttk.Label(parent, width=8)
        val_lbl.grid(row=row, column=2, padx=6)
        ttk.Label(parent, text=hint, foreground="gray").grid(row=row, column=3, sticky="w", padx=6)

        def _upd(*_):
            v = var.get()
            val_lbl.config(text=f"{v:.2f}" if isinstance(v, float) else str(int(v)))
        var.trace_add("write", _upd)
        _upd()
        parent.columnconfigure(1, weight=1)

    def _init_score_bars(self, names: list[str]) -> None:
        for w in self.score_frame.winfo_children():
            w.destroy()
        self.score_bars.clear()
        self.score_labels.clear()
        for i, name in enumerate(names):
            ttk.Label(self.score_frame, text=name, width=14)\
                .grid(row=i, column=0, sticky="w", padx=6, pady=2)
            bar = ttk.Progressbar(self.score_frame, mode="determinate", maximum=100)
            bar.grid(row=i, column=1, sticky="ew", padx=6, pady=2)
            lbl = tk.Label(self.score_frame, text="0.000", width=8, anchor="e",
                           font=("Consolas", 10))
            lbl.grid(row=i, column=2, padx=6)
            self.score_bars[name] = bar
            self.score_labels[name] = lbl
        self.score_frame.columnconfigure(1, weight=1)

    # ----- 设备相关 -----
    def _refresh_devices(self) -> None:
        devs = sd.query_devices()
        items = []
        self._device_indices: list[int] = []
        default_in = sd.default.device[0]
        default_idx = 0
        for i, d in enumerate(devs):
            if d["max_input_channels"] > 0:
                star = " *默认" if i == default_in else ""
                items.append(f"[{i}] {d['name']}{star}")
                self._device_indices.append(i)
                if i == default_in:
                    default_idx = len(items) - 1
        self.device_combo["values"] = items
        if items:
            saved_dev = (self.cfg.get("audio", {}) or {}).get("device")
            if saved_dev is not None and saved_dev in self._device_indices:
                self.device_combo.current(self._device_indices.index(saved_dev))
            else:
                self.device_combo.current(default_idx)

    def _selected_device(self) -> int | None:
        idx = self.device_combo.current()
        if idx < 0:
            return None
        return self._device_indices[idx]

    def _selected_keywords(self) -> list[str]:
        return [k for k, v in self.kw_vars.items() if v.get()]

    # ----- 控制 -----
    def _on_start(self) -> None:
        kws = self._selected_keywords()
        if not kws:
            messagebox.showwarning("提示", "至少选择一个唤醒词")
            return
        dev = self._selected_device()
        self._init_score_bars(kws)
        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.status_var.set("● 启动中...")
        try:
            self.worker.start(
                device=dev,
                models=kws,
                threshold=float(self.threshold_var.get()),
                trigger_frames=int(self.trigger_var.get()),
                cooldown_sec=float(self.cooldown_var.get()),
            )
        except Exception as e:
            messagebox.showerror("启动失败", str(e))
            self._on_stop()

    def _on_stop(self) -> None:
        self.worker.stop()
        self.start_btn.config(state="normal")
        self.stop_btn.config(state="disabled")
        self.status_var.set("● 已停止")
        self.level_bar["value"] = 0
        self.level_text.config(text="0")

    def _sync_params(self) -> None:
        try:
            self.worker.update_params(
                threshold=float(self.threshold_var.get()),
                trigger_frames=int(self.trigger_var.get()),
                cooldown_sec=float(self.cooldown_var.get()),
            )
        except Exception:
            pass

    def _save(self) -> None:
        new_cfg = {
            "audio": {
                "sample_rate": SAMPLE_RATE,
                "chunk_size": CHUNK_SIZE,
                "channels": 1,
                "device": self._selected_device(),
            },
            "wakeword": {
                "models": self._selected_keywords(),
                "threshold": round(float(self.threshold_var.get()), 3),
                "trigger_frames": int(self.trigger_var.get()),
                "cooldown_sec": round(float(self.cooldown_var.get()), 2),
            },
            "logging": {
                "console": True,
                "file": "logs/wake_events.log",
            },
        }
        try:
            save_config(new_cfg)
            self._log("已保存到 config.yaml", "info")
        except Exception as e:
            messagebox.showerror("保存失败", str(e))

    # ----- UI 事件循环 -----
    def _poll_queue(self) -> None:
        try:
            while True:
                kind, payload = self.ui_q.get_nowait()
                if kind == "scores":
                    for n, s in payload.items():
                        if n in self.score_bars:
                            self.score_bars[n]["value"] = float(s) * 100
                            self.score_labels[n].config(text=f"{float(s):.3f}")
                elif kind == "level":
                    pct = min(100, payload * 400)  # 简单换算
                    self.level_bar["value"] = pct
                    self.level_text.config(text=f"{pct:.0f}")
                elif kind == "wake":
                    name, score, ts = payload
                    self._log(f"🎯 [WAKE] {name}  score={score:.3f}  @ {ts}", "wake")
                    if self.dialog_var.get():
                        self._start_dialog_turn()
                elif kind == "log":
                    self._log(payload, "info")
                elif kind == "models":
                    self._init_score_bars(payload)
                elif kind == "status":
                    if payload == "running":
                        self.status_var.set("● 监听中")
                    else:
                        self.status_var.set("● 已停止")
                elif kind == "dialog_user":
                    self._log(f"🗣️  你: {payload}", "info")
                elif kind == "dialog_reply":
                    self._log(f"🤖 Loona: {payload}", "wake")
                elif kind == "dialog_done":
                    self._resume_after_dialog(bool(payload))
        except queue.Empty:
            pass
        self.root.after(50, self._poll_queue)

    def _log(self, msg: str, tag: str = "info") -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self.log_text.insert("end", f"[{ts}] {msg}\n", tag)
        self.log_text.see("end")
        # 限长
        if int(self.log_text.index("end-1c").split(".")[0]) > 500:
            self.log_text.delete("1.0", "100.0")

    # ----- 对话流程 -----
    def _start_dialog_turn(self) -> None:
        """唤醒后启动一轮对话（后台线程，避免卡 UI）。
        对话期间暂停唤醒检测，避免自己说话被自己唤醒。"""
        if self.in_dialog:
            self._log("正在对话中，忽略本次唤醒", "warn")
            return
        self.in_dialog = True
        device = self._selected_device()

        was_running = self.worker.running
        if was_running:
            self.worker.stop()  # 暂停麦克风占用
            self.ui_q.put(("status", "stopped"))

        def _job():
            try:
                def _push(m: str):
                    self.ui_q.put(("log", m))
                _push("=== 开始对话 ===")
                result = self.dialog_mgr.run_one_turn(device=device, log=_push)
                if result.get("ok"):
                    if result.get("user"):
                        self.ui_q.put(("dialog_user", result["user"]))
                    self.ui_q.put(("dialog_reply", result.get("reply", "")))
                else:
                    _push(f"对话失败: {result.get('error')}")
            except Exception as e:
                self.ui_q.put(("log", f"[对话异常] {e}"))
            finally:
                self.ui_q.put(("dialog_done", was_running))

        threading.Thread(target=_job, daemon=True).start()

    def _resume_after_dialog(self, was_running: bool) -> None:
        self.in_dialog = False
        self._log("=== 对话结束 ===", "info")
        if was_running:
            # 重新开始监听
            try:
                self.worker.start(
                    device=self._selected_device(),
                    models=self._selected_keywords(),
                    threshold=float(self.threshold_var.get()),
                    trigger_frames=int(self.trigger_var.get()),
                    cooldown_sec=float(self.cooldown_var.get()),
                )
            except Exception as e:
                self._log(f"恢复监听失败: {e}", "warn")


def main() -> None:
    # 预下载模型，避免首次启动卡 UI
    try:
        openwakeword.utils.download_models()
    except Exception:
        pass

    root = tk.Tk()
    try:
        # Windows 上更现代的主题
        style = ttk.Style()
        if "vista" in style.theme_names():
            style.theme_use("vista")
    except Exception:
        pass

    app = WakeApp(root)

    def on_close():
        app.worker.stop()
        root.destroy()
    root.protocol("WM_DELETE_WINDOW", on_close)
    root.mainloop()


if __name__ == "__main__":
    main()
