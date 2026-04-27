# 系统数据流与决策图

## 1. 整体管线 (运行时)

```mermaid
flowchart LR
    MIC[麦克风<br/>16kHz mono] --> AS[AudioStream<br/>80ms 帧]
    CAM[摄像头<br/>~14fps] --> CT[CameraTracker]

    AS --> VAD[Silero VAD<br/>vad_p ∈ 0..1]
    AS --> KWS[LoonaWakeWord<br/>DTW 关键词匹配]

    CT -->|MediaPipe<br/>FaceDetection| FACE[face_score<br/>distance]
    CT -->|帧差分 lower-half ROI| MOUTH[mouth_motion]

    VAD --> WG{WakeGate.step<br/>每 80ms}
    FACE --> WG
    MOUTH --> WG
    KWS --> WG

    WG -->|triggered + mode| BUS[EventBus]
    BUS --> APP[app_wake GUI / 业务层]
```

## 2. CameraTracker 内部 (MediaPipe 路径)

```mermaid
flowchart TD
    F[BGR frame] --> RGB[BGR→RGB]
    RGB --> MP{MediaPipe<br/>FaceDetection<br/>model_selection=0}
    MP -->|有检测| BBOX["relative_bbox<br/>→ (fx,fy,fw,fh) 像素"]
    MP -->|无检测| FALLBACK[face_ema *= decay<br/>mouth_motion = 0]
    BBOX --> CENTER[centeredness<br/>= 1 - 0.7·|cx-W/2|/W·...]
    BBOX --> SIZE[size_norm = min1, fh/H*3]
    CENTER --> FSCORE[face_raw = 0.5·c + 0.5·s + 0.2]
    SIZE --> FSCORE
    BBOX --> MROI["mouth ROI<br/>x: 0.20fw..0.80fw<br/>y: 0.62fh..0.95fh"]
    MROI --> RESIZE[resize 60×30 灰度]
    RESIZE --> DIFF["absdiff<br/>vs prev_mouth_gray"]
    DIFF --> SIG["mm = 8·mean_diff + 1.5·high_ratio<br/>baseline = min(mm 最近 50 帧)<br/>mouth_motion = clip(mm - baseline)"]
    FSCORE --> EMA1[face_ema<br/>= 0.6·old + 0.4·new]
    SIG --> OUT["输出: face_score / distance / mouth_motion"]
    FALLBACK --> OUT
```

回退: 若 `mediapipe` 不可用, `_use_mp=False`, 走 OpenCV Haar `detectMultiScale`,
后续逻辑与 bbox 输出一致。

## 3. WakeGate 决策 (5 触发路径 + 3 层 veto)

```mermaid
flowchart TD
    SIG["WakeSignals<br/>vad_p, face_p, mouth_p, kws_hit"] --> HOLD[mouth_hold = max(mouth_p, 0.75·prev)]
    HOLD --> THR["二值化<br/>v = vad ≥ 0.35<br/>f = face ≥ 0.30<br/>m = mouth_hold ≥ 0.20"]
    THR --> WIN["push 长窗 (28 帧 ~2.24s)<br/>派生短窗 (6 帧 ~480ms)"]
    WIN --> COOL{冷却中?<br/>1500ms}
    COOL -->|是| NOP[不触发]
    COOL -->|否| C{kws_hit<br/>非空?}
    C -->|是| MODEC["路径 C: 关键词命中<br/>mode='C' 直接触发"]
    C -->|否| VETO{anti-chew<br/>OR<br/>anti-idle<br/>命中?}

    VETO -->|是| BLOCK[抑制 A/B/B2/D]
    VETO -->|否| A{"短窗同步<br/>voice≥3 ∧ face≥3 ∧ mouth≥2<br/>∧ sync≥2 ∧ ratio≥0.40"}
    A -->|是| HUM{"sync 帧的 mouth_hold std<br/>≥ 0.10?"}
    HUM -->|否| BLOCK2[反哼歌否决]
    HUM -->|是| MODEA[路径 A]

    A -->|否| B{"长窗后置注视<br/>voice≥8 ∧ sync≥3 ∧<br/>近 480ms 静音 ∧ face≥5/6"}
    B -->|是| MODEB[路径 B]

    B -->|否| B2{"先说后看<br/>pre_v 3..12 ∧ post_m≥3<br/>∧ l_sync≤3"}
    B2 -->|是| MODEB2[路径 B2]

    B2 -->|否| D{"嘴部探测器死兜底<br/>voice≥5 ∧ face≥3 ∧<br/>raw_mouth_mean≤0.03"}
    D -->|是| MODED[路径 D]
    D -->|否| NOP
```

### Veto 详解

```mermaid
flowchart LR
    LW["长窗口最近 28 帧<br/>原始 mouth_p / 二值 v,m"] --> CHEW{mean(raw_mouth)<br/>≥ 0.40 ?}
    CHEW -->|是| V1[veto_chew<br/>嚼东西/读书/打哈欠]

    LW --> IDLE{"m_active% ≥ 0.40<br/>AND<br/>m%/v% ≥ 3.0<br/>(窗口 ≥ 14 帧)"}
    IDLE -->|是| V2[veto_idle<br/>嘴动多但语音少]

    V1 --> ABORT[阻断 A/B/B2/D<br/>路径 C 不受影响]
    V2 --> ABORT
```

## 4. 离线回归 (selftest50)

```mermaid
flowchart TD
    SAMP[samples/*.jsonl + .wav] --> LOAD[loadsample]
    LOAD --> REPLAY["replay 50 iters<br/>逐帧喂 WakeGate"]
    LOAD --> KWSC["KWS DTW per chunk<br/>缓存 hits"]
    KWSC --> REPLAY
    REPLAY --> AGG{触发?}
    AGG --> TPR[TPR = positive 命中率]
    AGG --> FPR[FPR = negative 命中率]
    AGG --> LAT["latency per mode<br/>= (frame_fire - frame_voice_start) · 80ms"]
    TPR --> REPORT[per-bucket fire rate<br/>+ miss/FP 列表]
    FPR --> REPORT
    LAT --> REPORT
```

## 5. 数据集状态 (2026-04-24)

```mermaid
pie title 404 离线样本 — Haar(冻结) vs MediaPipe(新)
    "Haar 旧数据" : 374
    "MediaPipe 新数据" : 30
```

> 当前 `selftest50` 92% 是 Haar 时代特征, 指标 (55.79/27.16) 不能反映
> MediaPipe 改造在生产侧的实际收益 — 需先按 GUI 红色横幅补录至均衡。

## 6. 各模块职责

```mermaid
graph LR
    subgraph 输入层
        AS2[loona/audio_stream.py]
        CAM2[loona/camera.py]
    end
    subgraph 特征层
        VAD2[loona/vad.py<br/>Silero ONNX]
        KWS2[loona/wakeword.py<br/>DTW]
    end
    subgraph 决策层
        WG2[loona/wake.py<br/>WakeGate]
    end
    subgraph 应用层
        REC[loona/recorder.py]
        EVT[loona/events.py]
        APP2[app_wake.py GUI]
    end
    AS2 --> VAD2 --> WG2
    AS2 --> KWS2 --> WG2
    CAM2 --> WG2
    WG2 --> EVT --> APP2
    AS2 --> REC
    CAM2 --> REC
```

参考: [docs/MEDIAPIPE_MIGRATION.md](MEDIAPIPE_MIGRATION.md) ·
[docs/ARCHITECTURE.md](ARCHITECTURE.md) ·
[docs/MODULES.md](MODULES.md)
