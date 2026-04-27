# Loona 多模态同步唤醒

只做一件事：**摄像头看到本人 + 嘴在动 + 听到人声**，三者**同步**成立 → 触发一次唤醒事件。
不做 ASR / LLM / TTS。

主要特性：
- 多模态融合：Silero VAD（语音）+ OpenCV Haar（人脸/嘴部）+ 时序滑窗一致性判定
- 5 条触发路径覆盖典型对话场景（同步说 / 后置注视 / 先说后看 / 嘴部失效兜底 / 关键词）
- 内置场景化样例采集 + 离线回归 / 50 次确定性自测，便于阈值迭代
- 不依赖云端、不发起任何网络请求

---

## 1. 环境准备

要求：Windows 10/11 + Python 3.11，麦克风 + 摄像头。

```powershell
cd d:\keyiroboot\loona-wakeup
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

国内网络可加镜像：

```powershell
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

---

## 2. 运行

```powershell
.\.venv\Scripts\Activate.ps1
$env:PYTHONIOENCODING='utf-8'
python app_wake.py
```

GUI 启动后会自动打开摄像头并启动监听。手动操作流程：

1. 在「麦克风」选择输入设备（默认即可）
2. 摄像头面板点 `📷 打开`，控制面板点 `▶ 启动监听`
3. 正对镜头自然说一句话 → 看到 `🔔 第 N 次唤醒` 即成功

---

## 3. 录样例 / 采集训练数据

右侧「录样例（按场景）」面板是核心调优入口：

1. 下拉菜单选择目标场景（带 🔴 急需 前缀的场景代表数据稀缺、急需补录）
2. 顶部红色横幅列出当前急需补录的场景
3. 设置时长 → 点 `🔴 录制当前场景` → 按指引动作
4. 录完后底部立即给出 `peak_rms / voice / face / mouth / sync` 帧统计 + 引擎是否触发

录制结果存放路径：

```
samples/
  positive/                   # 应当唤醒的样本
    a_near_*.{wav,jsonl}      # 近距离正面
    a_mid_*.{wav,jsonl}       # 中距离 (~1m)
    a_far_*.{wav,jsonl}       # 远距离 (~2m)
    a_tilt_*.{wav,jsonl}      # 侧脸 30°
    a_short_*.{wav,jsonl}     # 单词短句
    a_long_*.{wav,jsonl}      # 较长一句
    b_turn_to_look_*.{...}    # 先说完再抬头看
    b2_blind_then_look_*.{..} # 先盲说后凑脸
    c_kw_near_*.{wav,jsonl}   # 关键词「露娜」+ 指令
    c_kw_offscreen_*.{...}    # 背对镜头喊「露娜」
  negative_other/             # 画面里有人但不应唤醒（听 / 哼歌 / 自言自语）
  negative_offscreen/         # 画面外有人说话 / 走过
  negative_tv/                # 电视/扬声器播放语音
  negative_silence/           # 安静
  negative_in_view/           # 用户在画面里安静（实时反馈正确样本）
  negative_fp/                # 实时反馈：误唤醒样本
  wakeword/                   # 「露娜」DTW 模板（路径 C 用）
```

每条样例同时落两个文件：

- `*.wav` 16kHz mono int16 原音
- `*.jsonl` 每帧一行：`{"t":0.08,"vad":0.42,"face":0.71,"mouth":0.18,"rms":0.045}`

### 实时反馈按钮

主面板下方有 3 个反馈按钮，任意时刻点击都会立即把最近 6s 缓冲落盘到对应目录：

| 按钮 | 触发情况 | 存入 |
|---|---|---|
| ✅ 识别（该唤醒） | 触发了 → TP，未触发 → FN | `positive/realtime_*` 或 `positive/missed_realtime_*` |
| ❌ 不识别（没唤醒） | 触发了 → FP，未触发 → TN | `negative_fp/fp_realtime_*` 或 `negative_in_view/tn_realtime_*` |
| 🚨 误唤醒（立即记录） | 立即保存为 FP 样本 | `negative_fp/fp_realtime_*` |

反馈日志同时追加到 `samples/feedback.jsonl`。

---

## 4. 自测 / 离线评估

### 50 次确定性自测（推荐）

```powershell
python selftest50.py
```

输出每条触发路径的延迟分布、按场景的命中率、漏唤醒/误唤醒清单。
50 次重跑结果完全一致，可直接用于参数调优回归。

### 单场景诊断

```powershell
python scn_regress.py        # 含 KWS 路径的场景级回归
```

---

## 5. 默认配置（`loona/wake.py` `WakeConfig`）

当前生产参数（基于 352 样本 Pareto 调优）：

| 参数 | 默认 | 含义 |
|---|---|---|
| `voice_th`              | 0.35  | VAD 帧级人声门 |
| `face_th`               | 0.30  | 人脸朝向得分门 |
| `mouth_th`              | 0.20  | 嘴动 hold 信号门 |
| `short_window`          | 6     | 短窗口长度 (~480ms) |
| `short_voice_min`       | 3     | 短窗内 voice 帧 ≥ 3 |
| `short_face_min`        | 3     | 短窗内 face 帧 ≥ 3 |
| `short_mouth_min`       | 2     | 短窗内 mouth 帧 ≥ 2 |
| `short_sync_min`        | 2     | voice ∩ mouth 同帧 ≥ 2 |
| `short_sync_ratio_min`  | 0.40  | 同步比 ≥ 40% |
| `short_sync_run_min`    | 1     | 最长连续 v+m 同帧 ≥ 1 |
| `long_window`           | 28    | 长窗口长度 (~2.24s) |
| `long_voice_min`        | 8     | 路径 B：累计 voice ≥ 8 |
| `long_sync_min`         | 3     | 路径 B：累计 sync ≥ 3 |
| `long_face_recent_min`  | 5     | 路径 B：末段 6 帧 face 高 ≥ 5 |
| `b2_voice_min`          | 8     | 路径 B2 触发条件参见架构文档 |
| `b2_post_mouth_min`     | 3     | 路径 B2：后段 mouth 帧 ≥ 3 |
| `d_voice_min`           | 5     | 路径 D：累计 voice ≥ 5 |
| `d_face_min`            | 3     | 路径 D：累计 face ≥ 3 |
| `d_face_recent_min`     | 4     | 路径 D：末段 face 高 ≥ 4 |
| `d_max_mouth_mean`      | 0.03  | 路径 D：raw mouth 均值 ≤ 0.03（mouth 探测器死） |
| `mouth_hold_decay`      | 0.75  | 嘴动衰减保持系数 |
| `a_anti_hum_std_min`    | 0.10  | 反哼歌：sync 帧 mouth_hold 标准差下限 |
| `a_anti_chew_mean_mouth_max` | 0.40 | 反"持续嘴动"：raw mouth 均值上限 |
| `a_anti_idle_ratio_max` | 3.0   | 反"嘴动多语音少"：mouth_active / voice_active 比上限 |
| `a_anti_idle_mouth_min` | 0.40  | 反"嘴动多语音少"：mouth_active 触发阈值 |
| `a_anti_idle_min_window`| 14    | 反"嘴动多语音少"：长窗口至少 14 帧才检查 |
| `cooldown_ms`           | 1500  | 触发后冷却（毫秒） |

详细路径设计与 anti-FP 策略参见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

### 当前性能（352 样本 × 50 次确定性自测）

| 指标 | 值 |
|---|---|
| TPR（总召回） | **51.9%** |
| FPR（总误唤） | **22.1%** |
| Path A 中位延迟 | 720ms |
| Path C 关键词中位延迟 | 240ms |

对比上一版（55.7 / 28.6）：用 -3.8pp TPR 换 -6.5pp FPR，主要来自新增 `anti_idle` 否决（mouth-active / voice-active 比率特征），把 `fp_realtime` 误唤率 55.3% → 36.8%。

---

## 6. 文件结构

```
app_wake.py            GUI 入口（场景化录样例 + 实时反馈）
selftest50.py          50 次确定性自测 + 延迟统计
scn_regress.py         含 KWS 的场景级回归

requirements.txt
README.md
docs/
  ARCHITECTURE.md      多模态门设计与触发路径详解

loona/
  __init__.py          常量 SAMPLE_RATE / FRAME_MS / FRAME_SAMPLES
  audio_stream.py      麦克风采集 + ring buffer + 帧队列
  vad.py               Silero VAD ONNX 包装
  camera.py            OpenCV Haar 人脸检测 + 嘴部 ROI 帧间差分
  wake.py              多模态同步门（核心，5 条触发路径）
  wakeword.py          MFCC + DTW 个人化「露娜」唤醒（路径 C）
  recorder.py          样例落盘（wav + jsonl）
  events.py            事件总线（生产者→UI）

models/
  loona_keywords.txt
  sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01/   已下载未接入（备选升级路径）
  vosk-model-small-cn-0.22/                                未使用（可删）

samples/               录制的样例与反馈日志
```

---

## 7. 业务集成

`WakeGate` 是纯计算模块。要把唤醒事件送到下游（ASR/LLM/控制总线）只需在
`app_wake.py::WakeWorker._loop` 的 `if stats.triggered:` 分支后追加一次回调即可，
例如：

```python
if stats.triggered:
    requests.post("http://localhost:8080/wake", json={
        "mode": stats.mode, "ts": time.time()
    })
```

或单独在外部脚本里直接复用 `loona.wake.WakeGate` + 自己接入音视频源。
