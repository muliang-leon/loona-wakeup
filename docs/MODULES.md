# 模块手册（MODULES）

`loona/` 包内每个文件的职责、关键 API 与可调点。
所有模块互相只通过明确的小接口耦合，便于单独替换。

---

## `loona/__init__.py`

公开的全局常量。**改这些会影响整套数据流**：

```python
SAMPLE_RATE   = 16000   # Silero/MFCC/wakeword 都假定 16k
FRAME_MS      = 80
FRAME_SAMPLES = 1280    # = SAMPLE_RATE * FRAME_MS / 1000
```

---

## `loona/audio_stream.py`

实时麦克风采集 → 环形缓冲 + 帧队列。

### 类

| 类 | 用途 |
|---|---|
| `RingBuffer(seconds)` | 后向回看缓冲，用于实时反馈落盘最近 N 秒 |
| `AudioStream(device_index, gain)` | PortAudio 包装，提供 `frames_queue` |

### 关键设计

- sounddevice 回调线程**只做**：转 int16 → 软增益 → push ring → push queue
- 任何 ONNX/检测推理放在外部 worker 线程，不能阻塞回调
- 默认软增益 `fixed_gain=8.0`（笔记本麦风普遍偏小）

### 公开方法

```python
stream.start()
stream.stop()
pcm = stream.frames_queue.get(timeout=0.2)   # int16, len=FRAME_SAMPLES
last6s = stream.ring.snapshot_last(6.0)
```

### 可调点

- `RingBuffer` 容量在 `app_wake.py` 中按"反馈缓冲秒数"创建，默认 6s
- `fixed_gain` 太大会饱和触底噪上扬，太小会让 VAD 漏检；8.0 经验值

---

## `loona/vad.py`

Silero VAD v3 ONNX 包装。

### 类

```python
SileroVAD(model_path=None, sample_rate=16000)
  .process_chunk(pcm_int16) -> float   # 0..1, 最后一个 32ms 子帧的语音概率
  .reset()                              # 清 LSTM h/c
```

### 关键设计

- 复用 `openwakeword` 资源包里的 `silero_vad.onnx`，免单独下载
- 限制 ONNX 线程数 `intra=1, inter=1`，避免和音频回调争 CPU
- LSTM 状态 `h, c` 形状 `(2, 1, 64)` 持久维护

### 可调点

- VAD 本身没有阈值；阈值在 `wake.py` 的 `voice_th=0.35`

---

## `loona/camera.py`

OpenCV 摄像头独立线程 + 人脸 / 嘴部信号产出。

### 类

```python
CameraTracker(cam_index=0, width=640, height=480)
  .start() / .stop()
  .get_signals() -> (face_score, distance_m, noise)
  .get_mouth_motion() -> float  # 0..1
  .get_frame_bgr() -> np.ndarray  # 含 overlay 的预览帧
  .set_mouth_listener(cb)         # 每帧回调 cb(t, mouth_motion)
```

### 关键设计

- 独占摄像头线程，主线程只读最新值（无锁竞争）
- 启动时依次试 `(index, backend)` 组合（DSHOW / MSMF / ANY），要求真能 read 一帧
- mouth ROI 用人脸 bbox 下半部分，做帧间差分 + 滚动 baseline 抑制慢漂移

### 输出语义

| 信号 | 范围 | 公式（粗略） |
|---|---|---|
| `face_score` | 0..1 | 检出 + 居中度 + bbox 大小（足够近） |
| `distance` | m | `0.22 * 600 / face_h_px`，假设成人脸高 22cm |
| `mouth_motion` | 0..1 | ROI 灰度帧间差分 / baseline 比 |

### 已知局限（文档已多处提到）

- Haar Cascade 在侧脸 30°+ 召回崩溃 → `face_score≈0`
- 中远距离嘴部 ROI 像素 < 30² 时差分噪声化
- 计划用 MediaPipe 替换（见 [DESIGN.md §6.2](DESIGN.md#62-未来路线按-roi-排序)）

---

## `loona/wakeword.py`

MFCC + DTW 实现的个人化关键词「露娜」检测（路径 C 用）。

### 类

```python
LoonaWakeWord(template_dir="samples/wakeword")
  .process_chunk(pcm_int16) -> (hit: bool, label: str)
  .reset()
  .reload_templates()
```

### 关键设计

- 启动时扫描 `samples/wakeword/*.wav`，过质量门（`template_quality()`）保留模板
- 自适应阈值 `threshold = clip(median(template-template DTW) * 0.85, 12, 35)`
- 流式 2s 滑窗 → 中心化裁剪到主能量段 → 紧致性 ≥ 85% → DTW 比对所有模板
- 命中后内部 cooldown，避免连发

### 模板质量门

模板要保留必须满足：

- 时长 ≥ 0.4s
- 主能量段紧致性 ≥ 85%（避免录到长拖尾）
- 与已有模板 DTW 距离 ≥ 8（避免重复）

### 调优开关

| 参数 | 含义 |
|---|---|
| `PRE_EMPHASIS=0.97` | MFCC 预加重 |
| `N_MFCC=13` | MFCC 维度 |
| `gain=4.0`（process_chunk 内部） | 模板比对前的软增益 |
| `_buf` 触发条件 ≥ 0.4s | 短于这个长度的 voice burst 不参与比对 |

---

## `loona/wake.py` 🔵 **核心**

多模态同步唤醒门，5 路触发 + 3 层 anti-FP。

### 类

```python
WakeConfig                    # 所有阈值的 dataclass
WakeSignals(vad_p, face_p, mouth_p, kws_hit)   # 单帧输入
WakeStats(...)                # 单帧输出（含触发标记 + 调试字段）
WakeGate(cfg=None)
  .step(WakeSignals) -> WakeStats   # 每 80ms 调一次
  .reset()
```

### 完整 API 描述见 [ARCHITECTURE.md](ARCHITECTURE.md)

### 调优入口

100% 集中在 `WakeConfig` 的 24 个字段；不需要改 `step()` 实现就能覆盖典型调优。
新加 anti-FP 维度时，遵循「窄而准 + 默认开关可关闭」模式（见 `a_anti_idle_*` 三件套作为模板）。

---

## `loona/recorder.py`

把 N 秒 (音频 + 每帧信号) 落盘，用于离线复现。

### 类

```python
SampleRecorder(root="samples")
  .start(label, duration_sec, scenario="") -> (wav_path, jsonl_path)
  .feed(pcm_chunk, signals_dict)
  .stop()
  .is_active()
```

### 输出格式

```
samples/<label>/<scenario>_<timestamp>.wav        # 16kHz mono int16
samples/<label>/<scenario>_<timestamp>.jsonl      # 每帧一行
  {"t": 0.08, "vad": 0.42, "face": 0.71, "mouth": 0.18, "rms": 0.045}
```

`scenario` 为空则只用时间戳；带 scenario 时文件名前缀含场景标签（便于按场景过滤）。

`label` 决定一级目录，约定见 [OPERATIONS.md §样例目录](OPERATIONS.md#1-样例目录约定)。

---

## `loona/events.py`

后台多生产者 → UI 消费者的简单事件总线。

### 类

```python
@dataclass
class Event:
    kind: str         # log | state | intent | vad | partial | final | speak | error | metric
    payload: Any
    ts: float

EventBus(maxsize=1000)
  .put(kind, payload=None)
  .get_nowait() -> Event | None
```

### 关键设计

- `put_nowait` 队列满直接丢弃（UI 卡顿不阻塞主链路）
- 没有订阅模型，单消费者轮询（`App._poll` 50ms 一次）
- 集成下游业务时也走 `EventBus`：在 worker 里 `bus.put("wake", payload)`，主线程 `_poll` 转发给业务回调

---

## 依赖图

```
                  ┌──────────────┐
                  │ __init__.py  │ (常量)
                  └──────┬───────┘
                         │
           ┌─────────────┼──────────────┐
           ▼             ▼              ▼
    audio_stream.py   vad.py       wakeword.py
                                          │
                                          ▼
                                    (uses scipy.lfilter)

           ┌──────────────────────┐
           │ camera.py            │ (uses cv2 only)
           └──────────────────────┘

                wake.py (纯计算, 零依赖于上面任何模块)
                  ▲
                  │ 上层组合在 app_wake.py 中完成

                recorder.py / events.py 也是叶子节点
```

`wake.py` 故意保持零外部依赖（仅 stdlib + dataclass），便于在任意上下文中复用 `WakeGate`。
