# Loona 唤醒 + 语音识别 技术方案文档

> 适用版本：`app_v2.py` + `loona/` 模块（截止 2026-04-22）
> 目标：在桌面摄像头/麦克风环境下，做到 **多模态自然唤醒** + **离线高质量中文识别**，无显式唤醒词。

---

## 1. 总体架构

```
┌──────────────┐  ┌──────────────┐
│ 摄像头 (cv2) │  │ 麦克风 (sd)  │
└──────┬───────┘  └──────┬───────┘
       │ 30fps           │ 80ms 帧 (1280 samples @16kHz)
       ▼                 ▼
┌──────────────┐  ┌──────────────────┐
│ FaceProvider │  │ AudioStream      │
│  - 人脸概率  │  │  - 固定增益 ×8   │
│  - 嘴动概率  │  │  - RingBuffer 6s │
│  - 距离估计  │  │  - frames_queue  │
└──────┬───────┘  └────────┬─────────┘
       │                   │
       ▼                   ▼
┌────────────────────────────────────────────────────┐
│              Worker 线程 (DialogStateMachine)      │
│                                                    │
│  每帧:                                             │
│   1. SileroVAD.process_chunk → vad_p              │
│   2. KWS.process_chunk (每 3 帧)  → kws_p         │
│   3. face_provider() → face_p, mouth_p, dist      │
│   4. IntentFuser.update_and_check → score, trig   │
│   5. 自适应噪底/SNR/兜底投票 → final trigger      │
│                                                    │
│  状态:  IDLE ─────► CAPTURE ─────► IDLE           │
│                       │                            │
│                       ▼                            │
│                  WhisperASR.flush_final            │
│                       │                            │
│                       ▼                            │
│                  后处理流水线 → 最终文本           │
└────────────────────────────────────────────────────┘
       │
       ▼
┌──────────────┐
│   EventBus   │ ──► GUI (Tk after-poll, 50ms)
└──────────────┘
```

**线程模型**：
- 音频采集回调（sounddevice 内部线程）：只做"乘增益 + 入队"，永不阻塞
- Worker 线程：拉帧 → VAD/KWS/融合/状态机
- ASR 后台预加载线程（启动时启动，不阻塞 worker）
- GUI 主线程（Tk）：每 50ms 从 EventBus 拉事件渲染

---

## 2. 唤醒（多模态意图融合）

### 2.1 输入信号

| 信号 | 来源 | 范围 | 说明 |
|------|------|------|------|
| `vad_p` | Silero VAD ONNX | 0~1 | 帧级语音活动概率 |
| `kws_p` | openWakeWord | 0~1 | 唤醒词最高分（无显式词时为 0） |
| `face_p` | OpenCV Haar/MediaPipe | 0~1 | 面部正对屏幕的置信度 |
| `mouth_p` | 上下唇关键点距离 | 0~1 | 嘴部张合幅度 |
| `dist` | 双眼像素间距估算 | 米 | 用户到摄像头距离 |
| `noise_p` | 持续语音功率检测 | 0~1 | 电视/背景人声扣分项 |

### 2.2 融合公式（`loona/intent.py`）

```python
face_eff = face_p if face_p >= 0.1 else 0.5   # 镜头里没人按"未知"中性

kws_term = kws_p * w_kws
if kws_p > 0.5: kws_term += 0.3                # 显式词命中快捷通道

co_bonus = 0.2 if (face_p>0.6 and mouth_p>0.4 and vad_p>0.4) else 0  # 多模态共谋

score = (
    w_vad   * vad_p
  + kws_term
  + w_face  * face_eff
  + w_mouth * mouth_p
  + co_bonus
) * dist_decay
score -= w_noise * noise_p
score = clip(score, 0, 1)
```

**权重（最终生效）**：
- `w_vad=0.45`, `w_kws=0.40`, `w_face=0.30`, `w_mouth=0.30`, `w_noise=0.50`
- `far_field_meter=1.5`：超过 1.5 米线性衰减，最低乘 0.2

### 2.3 触发判定（`IntentFuser.update_and_check`）

满足全部条件才触发：
1. `vad_p ≥ 0.4 OR mouth_p ≥ 0.4` （**必须正在出声或嘴在动**）
2. `score ≥ enter_threshold = 0.50`
3. 持续 `enter_hold_ms = 160ms`（约 2 帧）
4. 距离上次触发 `≥ cooldown_ms = 2000ms`

### 2.4 反误唤醒护栏（`loona/state_machine.py`）

唤醒被 IntentFuser 触发后，仍要通过 **三道护栏**：

#### 护栏 1：自适应噪底 + SNR 检查
```python
# 在 vad_p < 0.1 的"真正持续静音帧"上采样麦克风 RMS
self._noise_samples.append(rms_now)               # 4s 滑窗
self._noise_floor = sorted_samples[len(samples)//4]   # 25% 分位数

# 触发时要求最近 250ms 内 max_rms ≥ noise_floor × 2.5（且 ≥ 0.010）
snr_min = max(0.010, self._noise_floor * 2.5)
if recent_max_rms < snr_min:
    # 拒绝唤醒，记录日志 "❌ 拒绝唤醒：SNR 不足"
```

#### 护栏 2：兜底投票（替代 IntentFuser，覆盖低 vad 场景）
```python
# 1.5s 滑窗（18 帧），任一帧满足 vad>=0.5 且 rms>=0.010 计 1 票
# 投票 ≥ 11 + max_rms ≥ max(0.012, noise×3) + face_p ≥ 0.2 才触发
# 兜底触发同样写入 last_trigger_ts，遵守 cooldown
```

#### 护栏 3：连续空识别熔断
```python
if 连续 3 次 ASR 空识别:
    enter_threshold += 0.08   # 临时抬高（封顶 0.75）
    6 秒后自动恢复 0.50
```

### 2.5 关键参数表（最终生效）

| 参数 | 值 | 说明 |
|------|----|------|
| `enter_threshold` | 0.50 | 融合分触发门槛 |
| `enter_hold_ms` | 160 | 持续超阈值时间 |
| `cooldown_ms` | 2000 | 触发后冷却 |
| SNR 倍数 | 2.5× | 噪底比例 |
| SNR 绝对底线 | 0.010 | 防安静过敏 |
| 兜底投票 | 11/18 | 1.5s 窗口 |
| 兜底 SNR 倍数 | 3× | |
| 兜底 face 要求 | ≥ 0.2 | 远场/无脸不兜底 |
| 噪底采样 | vad<0.1 | 真静音才采 |
| 噪底统计 | 25% 分位 | 偏低估计 |

---

## 3. 音频采集

### 3.1 参数（`loona/__init__.py`）
- `SAMPLE_RATE = 16000`
- `FRAME_MS = 80`
- `FRAME_SAMPLES = 1280`
- `RingBuffer = 6s`

### 3.2 关键改造（`loona/audio_stream.py`）
| 项 | 状态 | 原因 |
|----|------|------|
| **AGC** | **关闭** | 动态增益扭曲信号导致 Silero VAD 失效 |
| **固定增益 `fixed_gain=8.0`** | **启用** | 物理麦音量过低（rms 0.005）需软件补偿到 0.04+，线性放大不影响 VAD |

```python
# 回调线程仅做：
x = indata[:, 0] * fixed_gain                    # 线性放大
x = np.clip(x, -1.0, 1.0)                        # 防爆音
pcm = (x * 32767).astype(np.int16)
ring.push(pcm); frames_queue.put_nowait(pcm)
```

---

## 4. 语音识别 (ASR)

### 4.1 模型选型

| 选项 | 大小 | 速度（CPU int8） | 中文准确率 |
|------|------|---|---|
| Vosk-small-cn-0.22 | 50MB | <100ms | 中等（兜底用） |
| **faster-whisper small** | **460MB** | **~500-800ms/句** | **高（首选）** |
| faster-whisper medium | 1.5GB | ~2-3s/句 | 极高（速度受限） |

**配置**：`compute_type="int8"`, `device="cpu"`，HF 镜像 `https://hf-mirror.com`。
启动时**后台线程预加载**，不阻塞唤醒。Whisper 不可用自动回退 Vosk。

### 4.2 录音 → 识别流程

```
触发唤醒 → 进入 CAPTURE
   │
   ├─ 注入 pre-roll 0.8s（环形缓冲快照）
   │
   ├─ 持续喂入 PCM（asr_rms_gate=0.0，全帧喂入）
   │
   ├─ 判停条件（任一）:
   │    ① endpointer 静音超时 (long_silence=700ms)
   │    ② 连续静音 1500ms（low_energy_too_long）
   │    ③ 录音超过 6s（capture_max_seconds 兜底）
   │    ④ 用户人脸丢失超过 3s
   │
   └─ flush_final → 后处理流水线 → 输出文本
```

### 4.3 Whisper 调用参数（`loona/asr_whisper.py`）

```python
# 音频预处理
pcm -= np.mean(pcm)                              # DC 去偏
peak = np.max(np.abs(pcm))
gain = min(0.7 / peak, 20.0)                     # 强制峰值归一化到 0.7
pcm = np.clip(pcm * gain, -1, 1)

# 模型调用
model.transcribe(
    pcm,
    language="zh",
    beam_size=2,                # 速度/准确折中
    best_of=1,
    vad_filter=False,           # 关键：不让 Whisper VAD 把整段当静音丢
    condition_on_previous_text=False,   # 防上下文幻觉
    temperature=0.0,            # 关闭采样回退
    compression_ratio_threshold=2.4,
    log_prob_threshold=-1.0,
    no_speech_threshold=0.5,
    without_timestamps=True,    # 不要时间戳，更快
)

# 段级过滤
for seg in segments:
    if seg.no_speech_prob > 0.7: skip
    if seg.avg_logprob < -1.2:   skip
```

### 4.4 后处理流水线（顺序执行）

```
原始文本
   │
   ├─[1]─ 单字符过滤   ('1', '0', 'a' 等孤立字符 → 丢弃)
   │
   ├─[2]─ _collapse_repeats   (n-gram 重复折叠：'我们要不要看看' × 3 → 1)
   │
   ├─[3]─ _strip_leading_loose_digits   ('2 3 刚刚没听到' → '刚刚没听到')
   │     仅当开头≥2组、每组1-2位空格分隔数字、后接中文时剥离
   │
   ├─[4]─ _normalize_cn_numbers   ('一二三' → '123', '两千零二十四' → '2024')
   │     单字数词不转 ('我有三个苹果' 保留)
   │
   ├─[5]─ _to_simplified   (opencc t2s：'天氣' → '天气')
   │
   ▼
最终文本
```

### 4.5 状态机过滤（`state_machine.py`）

| 过滤项 | 条件 | 行为 |
|---|---|---|
| 无意义短音 | 单字、`{嗯,哦,啦,...}`、≤3 字同字符 | 丢弃 + 回 IDLE |
| 全英文短串 | ≤4 字符且全 ASCII 且不含数字 | 丢弃（防 'the' 误识别） |
| Vosk 兜底词 | ≤5 字 ∈ `{那个,这个,什么,...}` | 丢弃 |
| 过短无问句词 | < 2 字 且不含 `{什么,?,吗,看,听,...}` | 丢弃 |
| 同轮补充合并 | 上轮 final 后 ≤1.5s 又说话 | 用"，"拼接 |

---

## 5. 关键参数总表

### `DialogConfig`（`state_machine.py`）
```python
intent.enter_threshold     = 0.50
intent.enter_hold_ms       = 160
intent.cooldown_ms         = 2000
intent.w_vad               = 0.45
intent.w_noise             = 0.50

endpoint.short_silence_ms  = 300
endpoint.long_silence_ms   = 700
endpoint.voice_threshold   = 0.35
endpoint.min_speech_ms     = 200

pre_roll_seconds           = 0.8
capture_max_seconds        = 6.0
asr_rms_gate               = 0.0      # 全帧喂入
min_final_length           = 2

# 反误唤醒护栏
SNR_min_ratio              = 2.5
SNR_min_abs                = 0.010
fallback_votes             = 11/18    # 1.5s 窗口
fallback_face_min          = 0.2
empty_run_threshold        = 3        # 连续空识别熔断阈值
empty_run_threshold_step   = +0.08
empty_run_relax_seconds    = 6.0
```

### `AudioStream`
```python
fixed_gain                 = 8.0
ring_seconds               = 6.0
enable_agc                 = False    # 必须关闭
```

### Whisper
```python
model_name                 = "small"
compute_type               = "int8"
beam_size                  = 2
vad_filter                 = False
without_timestamps         = True
HF_ENDPOINT                = "hf-mirror.com"
```

---

## 6. 端到端时延预算

| 阶段 | 时长 |
|------|------|
| 用户开始说话 → 触发唤醒 | ~250ms（160ms hold + 帧延迟） |
| 唤醒 → 录音结束（用户停顿） | 700ms（long_silence） |
| 录音结束 → ASR 出结果 | 400-800ms（Whisper small int8） |
| ASR 完成 → GUI 显示 | ~50ms（Tk after poll） |
| **总计（用户感知）** | **~1.4-1.8s** |

---

## 7. 关键问题与修复历史

| # | 问题 | 根因 | 修复 |
|---|------|------|------|
| 1 | 完全不唤醒 | AGC 把信号扭曲使 Silero VAD 失灵 | 关闭 AGC |
| 2 | 麦克风音量过低（mic≈0.05） | 物理硬件偏低 | `fixed_gain=8.0` 软件预放大 |
| 3 | 监听卡死无响应 | Whisper 首次下载阻塞 worker | 后台线程预加载 |
| 4 | 重复幻觉 "我们要不要看看×12" | Whisper 长重复 | n-gram 折叠 |
| 5 | 幻觉 "这些是普通话的对话内容" | initial_prompt 回声 | 移除 prompt |
| 6 | 9 秒超时空识别 | Whisper 内置 VAD 把音频整段当静音 | `vad_filter=False` |
| 7 | 数字识别误丢 ('12345'→'') | `text.isdigit()` 过滤 | 只丢 1 位孤立数字 |
| 8 | 数字回声 "2 3 刚刚..." | initial_prompt prompt 复述 | `_strip_leading_loose_digits` |
| 9 | "一二三" 不是 "123" | Whisper 中文偏好汉字数词 | `_normalize_cn_numbers` |
| 10 | "天氣" 输出繁体 | small 模型偏好台湾语料 | opencc t2s |
| 11 | pre-roll 把上次说话粘进来 | pre-roll 1.5s + 6s ring | pre-roll 缩到 0.8s |
| 12 | 误唤醒爆刷（连续 30+ 次） | 兜底触发不遵守 cooldown | 兜底也写 last_trigger_ts |
| 13 | 安静时仍误唤醒 | 固定能量阈值不适应环境 | 自适应噪底 + SNR 倍数 |
| 14 | SNR 太严说话不触发 | 噪底估计偏高 + ×4 太严 | vad<0.1 才采 + 25% 分位 + ×2.5 |

---

## 8. 调优建议

### 用户主动说话不唤醒
- 降 `enter_threshold` 到 0.45
- 降 `enter_hold_ms` 到 120
- 降 SNR 倍数 2.5 → 2.0

### 误唤醒过多
- 升 `enter_threshold` 到 0.55
- 升 SNR 倍数 2.5 → 3.5
- 兜底投票 11 → 13
- 检查空识别熔断是否生效（看日志 "🔇"）

### 识别结果有缺字/截断
- 升 `pre_roll_seconds` 到 1.0
- 升 `endpoint.long_silence_ms` 到 900
- 升 `low_energy_too_long`（_capture_feed 内）到 2000ms

### 识别延迟太长
- 降 `endpoint.long_silence_ms` 到 500
- Whisper `beam_size` 改回 1
- 考虑换更小的 `tiny` 模型（速度 +3×，准确率明显下降）

### 数字识别错乱
- 检查后处理流水线 5 步是否都生效
- 单测脚本：
  ```powershell
  python -c "from loona.asr_whisper import _normalize_cn_numbers as n; print(n('一三八一二三四五'))"
  ```

---

## 9. 日志关键字速查

| 日志 | 含义 |
|------|------|
| `🔔 第 N 次唤醒` | 真正进入 CAPTURE |
| `❌ 拒绝唤醒：SNR 不足` | 护栏 1 拦截 |
| `兜底触发：滑动窗口语音` | 护栏 2 触发（vad/kws 不够时） |
| `🔇 连续 N 次空识别，临时抬高阈值` | 护栏 3 熔断 |
| `🔊 阈值已恢复到 0.50` | 熔断结束 |
| `判停: long_silence/low_energy/face_lost/max_duration` | 录音结束原因 |
| `📜 ASR原文: '...'` | Whisper 原始输出 |
| `✅ 已保存: '...'` | 后处理后最终结果 |
| `空识别，回到 IDLE` | 录到东西但识别为空 |
| `[INTENT] score= vad= kws= face= mouth= mic=` | 每秒一次的融合分快照 |

---

## 10. 文件清单

| 文件 | 职责 |
|------|------|
| `app_v2.py` | Tk GUI、面板、日志、唤醒计数、保存模式 |
| `loona/state_machine.py` | 状态机、唤醒护栏、CAPTURE 控制、后处理调度 |
| `loona/audio_stream.py` | 麦克风采集、固定增益、环形缓冲 |
| `loona/vad.py` | Silero VAD ONNX 包装 |
| `loona/kws.py` | openWakeWord 包装（可选） |
| `loona/intent.py` | 多模态融合 + 触发判定 |
| `loona/endpoint.py` | 静音判停 endpointer |
| `loona/camera.py` | 摄像头 + 人脸/嘴部信号源 |
| `loona/asr.py` | Vosk 流式 ASR（兜底） |
| `loona/asr_whisper.py` | **faster-whisper 主 ASR** + 后处理流水线 |
| `loona/lipsync.py` | 唇音同步相关性分析 |
| `loona/llm.py` / `loona/tts.py` | 当前 save-only 模式不调用 |
| `loona/events.py` | EventBus（线程安全队列） |

---

## 11. 依赖

```
sounddevice
numpy
opencv-python
Pillow
silero-vad（ONNX 文件）
openwakeword
vosk
faster-whisper
opencc-python-reimplemented   # 繁→简
pygame                        # TTS（save 模式可不装）
```

---

## 12. OS 配套要求

**Windows 麦克风增益**（重要）：用户麦克风物理输入过低时，软件 `fixed_gain=8.0` 是补偿；理想情况是 OS 层也调到合适：
1. `mmsys.cpl` → 录制 → 麦克风属性 → 级别 → **80~100**
2. 如有 **麦克风加强**：**+20 dB**
3. 高级 → 默认格式 **16000 Hz, 16 bit**

调好后日志中 `mic` 值应稳定在 0.1-0.4，触发更稳定。
