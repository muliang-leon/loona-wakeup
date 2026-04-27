# Loona 唤醒门架构

本文档详细说明 [`loona/wake.py`](../loona/wake.py) 的多模态同步门设计。

## 总览

```
                          每帧 80ms = 1280 samples @ 16k

  麦克风 ─► Silero VAD ─► vad_p ┐
                                ├─► 同步门 ── triggered ── 上层
  摄像头 ─► Haar face ─► face_p ┤             (mode A/B/B2/C/D)
        └─► mouth ROI ─► mouth_p┤
                                │
  音频 ─► MFCC + DTW   ─► kws_hit┘
```

每帧得到 `(vad_p, face_p, mouth_p, kws_hit)`，喂给 `WakeGate.step()`。
门内维护两个滑动窗口：

- **短窗 `short_window=6`** ≈ 480ms — 捕捉同步爆发
- **长窗 `long_window=28`** ≈ 2.24s — 捕捉前后异步语音/凝视

各路径在每一帧都被尝试，按优先级 C → A → B → B2 → D 第一个满足的路径触发。
触发后 `cooldown_ms=1500` 内不再触发，并清空窗口。

---

## 输入信号

| 信号 | 来源 | 量纲 | 默认门 |
|---|---|---|---|
| `vad_p`   | Silero VAD（[`loona/vad.py`](../loona/vad.py)）| 0–1 | `voice_th=0.35` |
| `face_p`  | OpenCV Haar 检出 + 居中度 + 大小（[`loona/camera.py`](../loona/camera.py)）| 0–1 | `face_th=0.30` |
| `mouth_p` | 嘴部 ROI 帧间差分（含滚动 baseline 抑制慢漂移）| 0–1 | `mouth_th=0.20`（作用于 hold 后） |
| `kws_hit` | DTW「露娜」（[`loona/wakeword.py`](../loona/wakeword.py)）| 字符串 | 命中即非空 |

### 音频额外硬闸（在 `app_wake.py::WakeWorker._loop` 注入）

VAD 在底噪上偶尔幻觉 0.5+，对近场强语音又有时漏检。所以做了双向 RMS 硬闸：

| RMS 范围 | 处理 |
|---|---|
| `< 0.030`  | `vad_p := 0`（屏蔽底噪幻觉） |
| `≥ 0.100`  | `vad_p := max(vad_p, 0.5)`（强能量必视为 voice） |
| 其他 | 保留 VAD 原值 |

### 嘴动衰减保持（mouth_hold）

新摄像头在 14 FPS 下 `mouth_p` 是稀疏脉冲（一帧 0.5 后立即归零），
所以在门内做衰减保持：

```python
mouth_hold = max(mouth_p, mouth_hold_decay * prev_mouth_hold)   # 默认 decay=0.75
m = mouth_hold >= mouth_th
```

效果：单脉冲被铺开到 ~3 帧，`short_sync_min` 才有可能满足。

---

## 5 条触发路径

### 路径 A — 短窗口同步爆发（覆盖 P0 case 1-4 + P1 case 5-7）

短窗 6 帧内同时满足：

```
voice_frames >= short_voice_min(3)
face_frames  >= short_face_min(3)
mouth_frames >= short_mouth_min(2)
sync_frames  >= short_sync_min(2)              # voice & mouth 同帧
sync_run_max >= short_sync_run_min(1)          # 最长连续 v+m 同帧段
sync_ratio   >= short_sync_ratio_min(0.40)     # sync / max(voice, mouth)
```

通过后再做两层 anti-FP（见下文 §Anti-FP）才标记 `triggered=True, mode="A"`。

### 路径 B — 后置注视（覆盖 P1 case 8 "说完后才等回复"）

长窗 28 帧内：

```
voice_total >= long_voice_min(8)
sync_total  >= long_sync_min(3)
最近 6 帧 voice_count == 0      （说完了）
最近 6 帧 face_count >= long_face_recent_min(5)   （在等回复）
```

### 路径 B2 — 先盲说后凑脸

长窗内一分为二，前段集中 voice、后段集中 mouth/face：

```
voice_total >= b2_voice_min(8)
mouth_total >= b2_mouth_min(5)
sync_total  <= b2_sync_max(3)                    （voice 与 mouth 几乎不重叠）
b2_pre_voice_min(3) <= pre_half_voice <= b2_pre_voice_max(12)
post_half_mouth >= b2_post_mouth_min(3)
post_half_mouth * 2 >= voice_total              （mouth 持续不短于 voice/2）
最近 6 帧 voice_count == 0
最近 6 帧 face_count >= long_face_recent_min(5)
```

### 路径 C — 关键词「露娜」

`kws_hit != ""` 立即触发，**不要求 face**（背对镜头喊也行）。
关键词命中本身已是强信号，不走 anti-FP。

`LoonaWakeWord` 实现：

- `samples/wakeword/*.wav` 中通过质量门的录音 → MFCC（13×3）→ 维护模板库
- 自适应阈值 = `clip(median(template-template DTW) * 0.85, 12, 35)`
- 流式 2s 滑窗 → 中心化裁剪到主能量段 → 紧致性 ≥85% → DTW 比对所有模板

### 路径 D — 嘴部探测器失效兜底

侧脸 30°+ / 中远距离时 Haar mouth ROI 几乎全 0，A/B/B2 全部失败。但这种情况下 voice 充足、face 偶尔可见。判定：

```
voice_total >= d_voice_min(5)
face_total  >= d_face_min(3)
最近 6 帧 voice_count <= d_silence_recent_max(1)
最近 6 帧 face_count  >= d_face_recent_min(4)
长窗内 raw mouth 均值 <= d_max_mouth_mean(0.03)   ← 关键：mouth 探测器死，不是嚼东西
```

---

## Anti-FP 策略

路径 A 触发前要再过两层否决，路径 B/B2 沿用全局 chew 否决：

### 1. 反哼歌（anti-humming）`a_anti_hum_std_min=0.10`

哼歌产生持续均匀的嘴部振动（闭嘴小幅振），说话产生张合脉冲。
计算 sync 帧上的 `mouth_hold` 标准差：

- `pstdev(sync_vals) < 0.10` → 视为哼歌，路径 A 否决
- 否则放行

### 2. 反"持续嘴动"（anti-chew/talking-to-others）`a_anti_chew_mean_mouth_max=0.40`

用户长时间在镜头前讲话/吃东西/读书时，长窗内 raw mouth 均值会一直 ≥ 0.7，
而真唤醒短句通常 ≤ 0.4（实验观察完全分离）。

- 长窗 raw mouth 均值 ≥ 0.40 → 全局否决（A/B/B2 都不触发）
- 路径 C/D 不受影响（C 已由关键词强信号兜底；D 本身要求 mouth 均值极低）

### 3. 反"嘴动多语音少"（anti-idle-mumble）`a_anti_idle_ratio_max=3.0` `a_anti_idle_mouth_min=0.40` `a_anti_idle_min_window=14`

补充 anti-chew 覆盖不到的场景：用户对镜头咳嗽 / 小声嘟囔 / 嘴动但并未真说话。
这种场景 mouth_p 高位但 voice_p 稀疏，`mouth_active / voice_active` 比值会明显偏高：

| 样本集 | mouth_active | voice_active | 比率 |
|---|---|---|---|
| `fp_realtime` (FP) | 0.84 | 0.25 | **3.36** |
| `_legacy negative_other` (FP) | 0.54 | 0.14 | **3.86** |
| `realtime` (TP) | 0.46 | 0.29 | 1.59 |
| `_legacy positive` (TP) | 0.50 | 0.36 | 1.39 |
| `a_near` (TP) | 0.07 | 0.36 | 0.19 |

触发条件（需同时满足）：

- 长窗口累计 ≥ 14 帧（~1.12s，以免冷启动误杀短句）
- 长窗 mouth_active 比例 ≥ 0.40
- mouth_active / voice_active ≥ 3.0

全局否决 A/B/B2，不影响 C/D。

收益（从 55.7/28.6 调到 51.9/22.1）：fp_realtime 21→18 以下，_legacy negative 5→3，TP a_near 29→27（轻微损失）。

---

## 当前性能（352 样本，50 次确定性自测）

| 指标 | 值 |
|---|---|
| TPR（总召回） | 51.9% |
| FPR（总误唤） | 22.1% |
| Path A 中位延迟 | 720ms |
| Path B 中位延迟 | 1800ms |
| Path B2 中位延迟 | 2320ms |
| Path C 中位延迟 | 240ms |
| Path D 中位延迟 | 2000ms |

**仍存在的结构性瓶颈**（参数无法解决）：

| 场景 | 命中 / 误唤 | 根因 |
|---|---|---|
| `a_tilt` (侧脸 30°) | 7.1% | OpenCV Haar 对非正面脸召回极差，face_p 整段≈0 |
| `a_mid` (中距 1m) | 38.5% | 中距离嘴部 ROI 太小，差分信号噪声化 |
| `n_hum` / `n_self_mutter` | 55.6% / 66.7% | 视听特征与正样本几乎一致 |
| `fp_realtime` | 55.3% | 用户在镜头前正常讲话，是结构性 FP |

**下一阶段提升路径**（需要换特征，不是调参）：

1. **MediaPipe Face Detection / FaceMesh** 替换 Haar — 侧脸/远距离召回飞跃，预计 a_tilt 7% → 40%+，a_mid 40% → 60%+
2. **MediaPipe FaceLandmarks lip-distance** 替换 ROI 差分 — 嘴动信号稳定，免抑制慢漂移
3. **关键词路径升级** — 用 sherpa-onnx KWS 替代 DTW（已下载模型在 `models/sherpa-onnx-kws-zipformer-*` 但暂未接入）

---

## WakeGate 状态字段（`WakeStats`）

供调试 GUI 渲染用：

| 字段 | 说明 |
|---|---|
| `voice_f / face_f / mouth_f / sync_f` | 短窗内各计数 |
| `sync_ratio` | `sync_f / max(voice_f, mouth_f)` |
| `long_voice_f / long_sync_f` | 长窗内累计 |
| `recent_voice_f / recent_face_f` | 末段 6 帧统计 |
| `triggered` | True 即本帧触发 |
| `mode` | "A" / "B" / "B2" / "C" / "D" |
| `kws_hit` | 关键词命中文本 |
| `cooling_down` | 是否在 cooldown 期 |

---

## 模块时序图

```
AudioStream._cb (PortAudio 回调线程)
   │ 转 int16 + 软增益
   ▼
frames_queue   (queue.Queue, maxsize=50)
   │
   │ pull (阻塞 200ms)
   ▼
WakeWorker._loop (后台线程)
   ├─► SileroVAD.process_chunk → vad_p
   ├─► RMS 硬闸调整 vad_p
   ├─► CameraTracker.get_signals/get_mouth_motion → face_p, mouth_p
   ├─► LoonaWakeWord.process_chunk → kws_hit
   ├─► WakeGate.step(WakeSignals(...)) → WakeStats
   ├─► SampleRecorder.feed (若正在录样例)
   ├─► self._buf.append (滚动 6s 缓冲, 用于实时反馈落盘)
   └─► EventBus.put("signals" / "wake")
                                            │
                                            ▼
                                  App._poll (Tk 主线程, 50ms 一次)
                                            │
                                  更新短/长窗 Label, 弹横幅, 蜂鸣
```

---

## 调优工作流

1. **录样本** → app GUI 中场景化录制 + 实时反馈按钮即时落盘 FP/FN
2. **跑回归** → `python selftest50.py` 看 TPR/FPR 与按场景命中率
3. **看 miss 信号** → 自定义脚本读 `samples/positive/<scn>_*.jsonl` 看 voice/face/mouth 分布
4. **决定方向**：
   - 若 miss 样本 face/voice/mouth 都正常 → 调 `WakeConfig` 阈值
   - 若 miss 样本 face_p ≈ 0 → 不要硬调，记下来等换 MediaPipe
   - 若负样本误唤集中在一类（哼歌/嚼）→ 加新的 anti-FP 维度
5. **改完一个参数** → 再跑 `selftest50.py` 确认 Pareto（TPR ↑ 必须看 FPR 不退太多）
