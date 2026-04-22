"""对话模块：ASR(Vosk) + LLM(Pollinations 免Key) + TTS(Edge-TTS)

被 GUI 调用，唤醒后启动一轮对话：
  1. 录用户语音（VAD 静音切断）
  2. Vosk 离线转中文文字
  3. Pollinations 在线 LLM 生成回复（无需 API Key）
  4. Edge-TTS 合成中文语音并用 pygame 播放
"""
from __future__ import annotations

import os
import io
import json
import asyncio
import tempfile
import threading
import urllib.request
import urllib.parse
import zipfile
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import sounddevice as sd


# ---------- 配置 ----------
ROOT = Path(__file__).parent
MODELS_DIR = ROOT / "models"
VOSK_MODEL_NAME = "vosk-model-small-cn-0.22"
VOSK_MODEL_DIR = MODELS_DIR / VOSK_MODEL_NAME
VOSK_MODEL_URL = f"https://alphacephei.com/vosk/models/{VOSK_MODEL_NAME}.zip"
# 国内镜像（如有可用源可在此添加）
VOSK_MODEL_MIRROR = VOSK_MODEL_URL  # 同源兜底

SAMPLE_RATE = 16000


# ============== Vosk 模型管理 ==============
def is_vosk_ready() -> bool:
    return VOSK_MODEL_DIR.exists() and (VOSK_MODEL_DIR / "am").exists()


def download_vosk_model(progress_cb: Optional[Callable[[str], None]] = None) -> bool:
    """下载并解压 Vosk 中文小模型 (~50MB)。"""
    def _log(msg: str) -> None:
        if progress_cb:
            progress_cb(msg)

    MODELS_DIR.mkdir(exist_ok=True)
    zip_path = MODELS_DIR / f"{VOSK_MODEL_NAME}.zip"

    if is_vosk_ready():
        _log(f"Vosk 模型已就绪: {VOSK_MODEL_DIR}")
        return True

    # 优先尝试国内镜像，再尝试官方源
    urls = [VOSK_MODEL_MIRROR, VOSK_MODEL_URL]
    for url in urls:
        try:
            _log(f"开始下载: {url}")
            tmp = zip_path.with_suffix(".part")
            with urllib.request.urlopen(url, timeout=30) as resp:
                total = int(resp.headers.get("Content-Length", 0))
                downloaded = 0
                last_pct = -1
                with open(tmp, "wb") as f:
                    while True:
                        chunk = resp.read(64 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total:
                            pct = int(downloaded * 100 / total)
                            if pct != last_pct and pct % 5 == 0:
                                _log(f"下载中 {pct}%  ({downloaded//1024}KB / {total//1024}KB)")
                                last_pct = pct
            tmp.rename(zip_path)
            _log("下载完成，正在解压...")
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(MODELS_DIR)
            try: zip_path.unlink()
            except Exception: pass
            if is_vosk_ready():
                _log(f"Vosk 模型已就绪: {VOSK_MODEL_DIR}")
                return True
            else:
                _log("解压后未找到模型目录，可能下载损坏")
        except Exception as e:
            _log(f"下载失败 ({url}): {e}")
            try: tmp.unlink()
            except Exception: pass
            continue
    return False


# ============== ASR：录音 + Vosk 转写 ==============
class VoskASR:
    def __init__(self, model_dir: Path):
        from vosk import Model as VModel, KaldiRecognizer, SetLogLevel
        SetLogLevel(-1)  # 屏蔽 vosk 大量调试输出
        self.model = VModel(str(model_dir))
        self._KaldiRecognizer = KaldiRecognizer

    def listen_and_transcribe(
        self,
        device: Optional[int] = None,
        max_seconds: float = 8.0,
        silence_seconds: float = 1.2,
        rms_threshold: float = 0.012,
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> str:
        """录音直到检测到 silence_seconds 秒静音 或达到 max_seconds。返回识别文字。"""
        def _log(m: str):
            if progress_cb: progress_cb(m)

        rec = self._KaldiRecognizer(self.model, SAMPLE_RATE)
        chunk = 4000  # 250ms @ 16kHz
        silence_chunks_needed = int(silence_seconds * SAMPLE_RATE / chunk)
        max_chunks = int(max_seconds * SAMPLE_RATE / chunk)

        _log("[ASR] 请说话...")
        silent_run = 0
        total = 0
        heard_voice = False
        with sd.InputStream(
            samplerate=SAMPLE_RATE, channels=1, dtype="int16",
            blocksize=chunk, device=device,
        ) as stream:
            while total < max_chunks:
                data, _ = stream.read(chunk)
                pcm = data[:, 0].copy()
                rms = float(np.sqrt(np.mean((pcm.astype(np.float32) / 32768) ** 2)))
                if rms > rms_threshold:
                    heard_voice = True
                    silent_run = 0
                else:
                    silent_run += 1

                rec.AcceptWaveform(pcm.tobytes())
                total += 1

                # 听到语音后，连续静音超阈值 -> 结束
                if heard_voice and silent_run >= silence_chunks_needed:
                    break
                # 一直没听到语音，2 秒后超时
                if not heard_voice and total > int(2.0 * SAMPLE_RATE / chunk):
                    _log("[ASR] 没听到声音")
                    return ""

        result = json.loads(rec.FinalResult())
        text = (result.get("text", "") or "").replace(" ", "")
        _log(f"[ASR] 识别结果: {text!r}")
        return text


# ============== LLM：Pollinations 免Key 在线 ==============
def llm_reply(
    user_text: str,
    system_prompt: str = "你是 Loona，一只活泼可爱的桌面陪伴小机器人。请用轻松、口语化的中文简短回答（不超过两句话）。",
    timeout: float = 15.0,
) -> str:
    """用 Pollinations.ai 免 Key 在线 LLM。失败则返回兜底回复。"""
    if not user_text.strip():
        return "我没听清楚，你再说一遍好不好？"

    # 兜底关键词回复
    fallback_map = {
        "你好": "你好呀！我是 Loona！",
        "你是谁": "我是 Loona，你的桌面小伙伴！",
        "再见": "拜拜，下次再聊！",
        "时间": "时间嘛，看看右下角啦~",
    }

    try:
        prompt = f"{system_prompt}\n\n用户: {user_text}\nLoona:"
        url = "https://text.pollinations.ai/" + urllib.parse.quote(prompt)
        req = urllib.request.Request(url, headers={"User-Agent": "loona-wakeup/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read().decode("utf-8", errors="ignore").strip()
        # 简单清洗
        if data and len(data) < 500:
            return data
    except Exception:
        pass

    # 降级到关键词
    for k, v in fallback_map.items():
        if k in user_text:
            return v
    return f"你说的是「{user_text}」对吧？我还在学习中哦~"


# ============== TTS：Edge-TTS + pygame 播放 ==============
async def _edge_tts_to_file(text: str, voice: str, out_path: Path) -> None:
    import edge_tts
    communicate = edge_tts.Communicate(text=text, voice=voice)
    await communicate.save(str(out_path))


def speak(text: str, voice: str = "zh-CN-XiaoxiaoNeural",
          progress_cb: Optional[Callable[[str], None]] = None) -> None:
    """合成 + 播放（阻塞直到播完）。"""
    def _log(m: str):
        if progress_cb: progress_cb(m)
    if not text.strip():
        return

    out = Path(tempfile.gettempdir()) / f"loona_tts_{os.getpid()}.mp3"
    try:
        _log(f"[TTS] 合成: {text[:40]}...")
        asyncio.run(_edge_tts_to_file(text, voice, out))
    except Exception as e:
        _log(f"[TTS] Edge-TTS 失败: {e}")
        return

    try:
        import pygame
        if not pygame.mixer.get_init():
            pygame.mixer.init()
        pygame.mixer.music.load(str(out))
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            pygame.time.wait(80)
        pygame.mixer.music.unload()
    except Exception as e:
        _log(f"[TTS] 播放失败: {e}")
    finally:
        try: out.unlink()
        except Exception: pass


# ============== 一轮对话编排 ==============
class DialogManager:
    def __init__(self):
        self.asr: Optional[VoskASR] = None

    def ensure_ready(self, log: Optional[Callable[[str], None]] = None) -> bool:
        if self.asr is not None:
            return True
        if not is_vosk_ready():
            if log: log("Vosk 模型未就绪，开始下载...")
            ok = download_vosk_model(progress_cb=log)
            if not ok:
                if log: log("Vosk 模型下载失败，请手动放置模型到 models/ 目录")
                return False
        try:
            self.asr = VoskASR(VOSK_MODEL_DIR)
            if log: log("Vosk ASR 已加载")
            return True
        except Exception as e:
            if log: log(f"Vosk 加载失败: {e}")
            return False

    def run_one_turn(
        self,
        device: Optional[int] = None,
        log: Optional[Callable[[str], None]] = None,
    ) -> dict:
        if not self.ensure_ready(log=log):
            return {"ok": False, "error": "ASR 未就绪"}
        # 1. 提示音可选（这里跳过）
        # 2. ASR
        user_text = self.asr.listen_and_transcribe(device=device, progress_cb=log)
        if not user_text:
            speak("我没听清呢，再说一次嘛~", progress_cb=log)
            return {"ok": True, "user": "", "reply": "(no voice)"}
        # 3. LLM
        if log: log("[LLM] 思考中...")
        reply = llm_reply(user_text)
        if log: log(f"[LLM] 回复: {reply}")
        # 4. TTS
        speak(reply, progress_cb=log)
        return {"ok": True, "user": user_text, "reply": reply}


# ============== 命令行测试 ==============
if __name__ == "__main__":
    def p(m): print(m)
    dm = DialogManager()
    if not dm.ensure_ready(log=p):
        print("初始化失败")
        raise SystemExit(1)
    print("说话试试...")
    r = dm.run_one_turn(log=p)
    print("结果:", r)
