# 运营手册（OPERATIONS）

如何采集样例、跑回归、找瓶颈、做调参、排查故障。

---

## 1. 样例目录约定

```
samples/
  positive/                   # 应当唤醒
    a_near_*                  # 近距离正面
    a_mid_*                   # 中距 ~1m
    a_far_*                   # 远距 ~2m
    a_tilt_*                  # 侧脸 30°
    a_short_*                 # 单词短句
    a_long_*                  # 较长一句
    b_turn_to_look_*          # 先说完再抬头看（路径 B）
    b2_blind_then_look_*      # 先盲说后凑脸（路径 B2）
    c_kw_near_*               # 关键词「露娜」+ 指令
    c_kw_offscreen_*          # 背对镜头喊「露娜」
    realtime_*                # 实时反馈：✅ 识别且确实触发
    missed_realtime_*         # 实时反馈：✅ 识别但漏唤醒（FN）

  negative_other/             # 画面里有人但不应唤醒
    n_hum_*                   # 哼歌
    n_listen_*                # 安静听他人说
    n_self_mutter_*           # 自言自语
    n_other_in_view_*         # 旁人在画面里说话
  negative_offscreen/         # 画面外有人说话 / 走过
    n_offscreen_talk_*
    n_walk_by_*
  negative_tv/                # 电视/扬声器播放语音
    n_tv_no_face_*
    n_tv_with_face_*
  negative_silence/           # 安静
    n_silence_empty_*
    n_silence_with_face_*
  negative_in_view/           # 用户在画面里安静（实时反馈 TN）
    tn_realtime_*
  negative_fp/                # 实时反馈：误唤醒 FP
    fp_realtime_*

  wakeword/                   # 路径 C 的「露娜」DTW 模板
    *.wav

  feedback.jsonl              # 实时反馈日志（每次按按钮一行）
```

每条样例同时落盘：

| 文件 | 内容 |
|---|---|
| `<scn>_<ts>.wav`   | 16kHz mono int16 原音 |
| `<scn>_<ts>.jsonl` | 每帧一行 `{t, vad, face, mouth, rms}` |

---

## 2. 录样例工作流

### 2.1 GUI 按场景录制（首选）

1. `python app_wake.py`，自动开摄像头 + 监听
2. 右侧「录样例（按场景）」面板下拉菜单选场景
   - 标 🔴 急需 前缀的是数据稀缺的场景
   - 顶部红色横幅列出所有急需场景
3. 设置时长（默认 5s）
4. 点 `🔴 录制当前场景` → 按 GUI 提示动作
5. 录完后底部立即给出统计：`peak_rms / voice / face / mouth / sync` 帧数 + 是否触发

录完一批后立即跑回归（§3）确认新数据合理。

### 2.2 实时反馈按钮

GUI 主面板下方 3 个按钮，任意时刻点击都会立即把最近 6s 缓冲落盘：

| 按钮 | 触发情况 | 存入 |
|---|---|---|
| ✅ 识别（该唤醒） | 触发了 → TP，未触发 → FN | `positive/realtime_*` 或 `positive/missed_realtime_*` |
| ❌ 不识别（没唤醒） | 触发了 → FP，未触发 → TN | `negative_fp/fp_realtime_*` 或 `negative_in_view/tn_realtime_*` |
| 🚨 误唤醒 | 立即记录为 FP | `negative_fp/fp_realtime_*` |

每次按按钮同时追加一行到 `samples/feedback.jsonl`。

### 2.3 录关键词模板

为路径 C 录「露娜」：

1. `samples/wakeword/` 目录直接放 1-2s 的 `.wav`（16kHz mono）
2. 程序启动时自动过质量门（详见 [MODULES.md - wakeword](MODULES.md#loonawakeword)）
3. 推荐 5-10 段不同语气的录音

---

## 3. 自测 / 回归

### 3.1 50 次确定性自测（核心工具）

```powershell
.\.venv\Scripts\Activate.ps1
$env:PYTHONIOENCODING='utf-8'
python selftest50.py
```

输出：

- 总 TPR / FPR + 50 次结果一致性校验
- 每条触发路径的延迟分布（mean / median / p25 / p75 / max）
- 每个 (label, scenario) 桶的命中率与延迟
- 完整漏唤醒清单（按场景）
- 完整误唤醒清单（达 50% 命中的负样本）

完成时间 ~10 秒（352 样本）。
**任何参数改动后第一件事就是跑这个**。

### 3.2 单场景回归（含 KWS 路径）

```powershell
python scn_regress.py
```

比 selftest50 慢一点，但会把路径 C（关键词）也跑一遍。

---

## 4. 调优工作流

### 4.1 标准循环

1. **观察** — `selftest50.py` 找当前最差的桶
2. **分类** — 漏召回 / 误唤醒？是哪条路径？
3. **诊断** — 读漏样本的 `.jsonl` 看 voice / face / mouth 分布
4. **决策**：
   - 信号都正常但 gate 没触发 → 调阈值
   - 某个信号本身就坏（例如 face_p≈0）→ **不要硬调阈值**，记录到瓶颈清单（[DESIGN.md §6.1](DESIGN.md#61-结构性瓶颈参数无法解决)），等换特征
   - 负样本误唤集中在一类（哼歌/嚼/嘟囔）→ 加新 anti-FP 维度
5. **验证** — 改完再跑 `selftest50.py`，看 Pareto：TPR 上升必须配 FPR 不退太多
6. **记录** — 在 [DESIGN.md §5 演进历程](DESIGN.md#5-演进历程)加一行

### 4.2 添加新 anti-FP 维度（模板）

参考 `a_anti_idle_*` 三件套：

```python
# WakeConfig:
my_veto_threshold: float = X.X
my_veto_min_window: int = N
# 设特殊值（例如 1e9 / 0）作为关闭开关

# WakeGate.step():
veto_my = False
if (self.cfg.my_veto_threshold < SOMETHING_LARGE
        and len(self._win) >= self.cfg.my_veto_min_window):
    feature = compute_feature(self._win)
    if feature >= self.cfg.my_veto_threshold:
        veto_my = True

# 在 if not cooling: 分支里
elif veto_chew or veto_idle or veto_my:
    pass
```

设计要求：

- **可关闭**：默认值或特殊值能完全 bypass
- **窄而准**：负样本 / 正样本特征要有清晰间隔（要先用诊断脚本看分布）
- **只杀模糊路径**：通常只 veto A/B/B2，不 veto C（关键词强信号）和 D（已有自带约束）

### 4.3 离线特征分布诊断

简易模板（写在临时脚本里、跑完即弃）：

```python
import json, wave, numpy as np
from pathlib import Path

def load(p):
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    return rows

# 比较两类样本的某个特征
for cat, paths in [("FP", list(Path("samples/negative_fp").glob("*.jsonl"))),
                   ("TP", list(Path("samples/positive").glob("realtime_*.jsonl")))]:
    vals = []
    for p in paths:
        rows = load(p)
        m = np.array([float(r.get("mouth",0)) for r in rows])
        vals.append(m.mean())   # 替换为你想看的特征
    a = np.array(vals)
    print(f"{cat:>3} mean={a.mean():.3f} med={np.median(a):.3f} p25={np.percentile(a,25):.3f} p75={np.percentile(a,75):.3f}")
```

如果两类特征完全分离（FP p25 > TP p75 或反之），就找到了一个有效 veto 维度。

---

## 5. 业务集成

`WakeGate` 是纯计算模块。把唤醒事件交给下游：

### 5.1 复用 `app_wake.py`

最简单：在 `app_wake.py::WakeWorker._loop` 的 `if stats.triggered:` 后加回调：

```python
if stats.triggered:
    self.bus.put("wake", {"mode": stats.mode, "ts": time.time()})
    # 例：HTTP POST 到下游
    requests.post("http://localhost:8080/wake",
                  json={"mode": stats.mode, "ts": time.time()},
                  timeout=0.5)
```

### 5.2 嵌入式集成

只引入 `loona/wake.py`（零依赖），自己接音视频源：

```python
from loona.wake import WakeGate, WakeConfig, WakeSignals

gate = WakeGate(WakeConfig())  # 或自定义参数
# 每 80ms 一帧:
stats = gate.step(WakeSignals(vad_p=..., face_p=..., mouth_p=..., kws_hit=""))
if stats.triggered:
    handle_wake(stats.mode)
```

---

## 6. 故障排查

### 6.1 启动失败

| 现象 | 可能原因 | 处理 |
|---|---|---|
| `silero_vad.onnx not found` | openWakeWord 资源没装 | `pip install openwakeword==0.6.0` 重装 |
| 摄像头打不开 | 上一进程未释放 / 后端不支持 | 先关所有用摄像头的程序，或换 `cam_index` |
| 麦克风无信号 | 系统默认输入设备错 | GUI 麦克风下拉重新选 |
| `cv2.error: !_src.empty()` | 摄像头驱动异常 | 重启摄像头 / 切 USB 口 |

### 6.2 触发表现异常

| 现象 | 诊断 | 处理 |
|---|---|---|
| 完全不触发 | GUI 短窗 / 长窗统计是不是动？ | 检查麦克风音量、摄像头是否对人 |
| 频繁误唤醒 | 看 stats.mode 主要是哪条路径 | 录 5-10 条 FP 样本 → 跑 §4.3 → 加 anti-FP 维度 |
| 短句漏唤醒 | 漏样本的 `mouth_p` 是不是全 0？ | 中远距离结构性问题，考虑距离更近 |
| 侧脸漏唤醒 | `face_p` 整段是不是 0？ | 已知 Haar 限制，等 MediaPipe 接入 |
| 哼歌触发 | anti-hum 是不是被关闭？ | `a_anti_hum_std_min` 应 ≥ 0.10 |

### 6.3 自测结果跳变

- 检查是否动过 `WakeGate` 内部状态（应该只通过 `WakeConfig` 调）
- 检查路径 C：含 KWS 的回归非确定性（DTW + 模板顺序），用 `selftest50.py`（不含 C）验稳定性
