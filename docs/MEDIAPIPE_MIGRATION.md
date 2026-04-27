# MediaPipe 人脸检测器迁移记录 (2026-04-24)

## 背景

原 [`loona/camera.py`](../loona/camera.py) 使用 OpenCV `CascadeClassifier`
(Haar) 做人脸检测。在 50 次确定性自测中暴露出固有死区:

- `a_tilt` (侧脸约 30°): 触发率仅 7.1% — Haar 对 ±30° 之外的侧脸基本召不回
- `b_turn_to_look`: face 信号在转头瞬间频繁掉到 0, 影响 path B 命中
- 远距离 (`a_far`) / 弱光下小脸召回不稳

之前的 6 轮纯参数调优 (调阈值 / 窗口 / veto) 全部回退,
原因是 fp_realtime 与 TP_realtime 在 vad/face/mouth 三维特征上分布严重重叠,
**简单特征的 Pareto 前沿已耗尽** — 必须做结构性改造。

## 改动

### 依赖

- 新增 `mediapipe==0.10.14`
- numpy 锁定 `<2.0` (mediapipe 0.10.x 会强升 numpy 到 2.x, 与 onnxruntime 1.17.3 不兼容)
- [requirements.txt](../requirements.txt) 已更新

### 代码

[`loona/camera.py`](../loona/camera.py):

1. 顶部 try-import `mediapipe`, 失败时回落 Haar (保证可运行)
2. `CameraTracker.__init__` 优先创建 `mp.solutions.face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5)`
3. `_loop` 中先 BGR→RGB → `_mp_detector.process()`, 拿到的 `relative_bounding_box`
   转为像素 `(fx, fy, fw, fh)` 与 Haar 输出格式完全一致
4. **下游所有计算 (face_score / distance / mouth ROI / mouth_motion) 保持不变**
   — 这是关键: 让新录数据与历史 jsonl 在量纲上同源, 否则下游阈值需要全部重训
5. 公开 API (`start/stop/get_signals/get_mouth_motion/get_frame_bgr/set_mouth_listener`) 零改动

### 测试 GUI

[`app_wake.py`](../app_wake.py) 中 `SCENARIOS` 把所有受 MediaPipe 影响的场景标 `need=True`:

- `positive/*` 全部 (10 项)
- `negative_other/*` 全部 (4 项: n_listen / n_hum / n_self_mutter / n_other_in_view)

下拉框对应项加 `🔴 急需 ` 前缀, 顶部红色横幅说明原因。

## 不需要重录的目录

| 目录 | 原因 |
|---|---|
| `negative_offscreen/` | 人在画外, 两种检测器均返回 0 |
| `negative_silence/` | 无声无脸 |
| `negative_tv/` | 电视小脸 MediaPipe 也通常召不回, 距离判据会过滤 |
| `wakeword/` | 走 DTW 模板, 不依赖 face 通道 |

## 现状 (2026-04-24)

| 类别 | Haar 旧 | MediaPipe 新 |
|---|---:|---:|
| positive | 220 | 22 |
| negative_other | 41 | 8 |
| negative_in_view | 41 | 0 |
| negative_fp | 47 | 0 |
| 其他 | 25 | 0 |

[`selftest50.py`](../selftest50.py) 当前结果 (混合数据 404 个, 92% 仍是 Haar):

- TPR 55.79% / FPR 27.16% / DETERMINISTIC
- 该数据集**不能反映**生产侧改动收益

实测验证: `a_tilt_20260424_15*.jsonl` (MediaPipe 时段)
`face_hi% = 1.00`, 而同场景 11:* (Haar 时段) 仅 0.18~0.57 — 改善显著。

## 后续

1. 按测试窗口红色横幅指引补录 14 类 MediaPipe 样本至 ≥15 条/类
2. 重跑 [selftest50.py](../selftest50.py) 建立新基线
3. 如新基线下仍有明确的 Pareto 改进点, 再做参数 sweep
4. 否则进入业务层方案 (说话人嵌入 / 注视估计 / 物理按键确认)

## 验证命令

```powershell
python -c "from loona.camera import CameraTracker; t=CameraTracker(); print('use_mp =', t._use_mp)"
# 期待: use_mp = True
```
