# Loona Wake-Word Demo

基于 [openWakeWord](https://github.com/dscripka/openWakeWord) 的 Windows 语音唤醒最小实现。

## 一次性环境准备

```powershell
cd d:\keyiroboot\loona-wakeup
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

国内网络慢可以加镜像：
```powershell
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

## 日常使用

每次开新终端先激活虚拟环境：
```powershell
.\.venv\Scripts\Activate.ps1
```

### 1. 列出麦克风设备
```powershell
python list_devices.py
```

### 2. 录 5 秒测试麦克风
```powershell
python record_test.py
```
然后双击 `test.wav` 听一下能不能听到自己。

### 3. 启动唤醒检测
```powershell
python wake.py
```
对着麦克风说 **"Hey Jarvis"** 或 **"Alexa"**，看到 `[WAKE] hey_jarvis ...` 就成功了。

## 调参

编辑 `config.yaml`：
- `threshold`：误触多 → 调高（0.6~0.8），不灵 → 调低（0.3~0.4）
- `trigger_frames`：连续 N 帧才算触发，防瞬时误判
- `cooldown_sec`：触发后冷却时间
- `models`：可选 `alexa / hey_jarvis / hey_mycroft / hey_rhasspy`

## 接入业务

修改 `wake.py` 里的 `on_wake()` 函数，例如：

```python
def on_wake(keyword, score, ts):
    # 通知注意力模块
    requests.post("http://localhost:8080/attention/wake", json={...})
    # 启动 ASR 录音识别后续指令
    start_asr()
```
