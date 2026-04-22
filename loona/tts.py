"""可打断的句级流式 TTS 播放器。

- 上层把句子 push 进队列；后台线程依次合成 + 播放
- stop() 立即停止当前播放并清空队列（用于打断）
- pause()/resume() 用于误打断恢复（pause 会保留剩余句子，resume 从下一句开始）
"""
from __future__ import annotations

import asyncio
import os
import queue
import tempfile
import threading
from pathlib import Path
from typing import Optional


class TTSPlayer:
    def __init__(self, voice: str = "zh-CN-XiaoxiaoNeural"):
        self.voice = voice
        self._q: queue.Queue[str | None] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._paused = threading.Event()
        self._current_file: Optional[Path] = None
        self._mixer_inited = False
        self._on_finish = None  # 播放完所有句子的回调

    # ----- 控制 -----
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._paused.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def speak(self, sentence: str) -> None:
        if sentence and sentence.strip():
            self._q.put(sentence.strip())

    def end_of_reply(self, on_finish=None) -> None:
        """标记本轮 TTS 句子推送完毕；播放完后会触发 on_finish。"""
        self._on_finish = on_finish
        self._q.put(None)

    def stop(self) -> None:
        """立即停止播放并清空队列（用户真打断）。"""
        self._stop.set()
        # 清空队列
        while not self._q.empty():
            try: self._q.get_nowait()
            except queue.Empty: break
        try:
            import pygame
            if self._mixer_inited and pygame.mixer.get_init():
                pygame.mixer.music.stop()
        except Exception:
            pass

    def pause(self) -> None:
        """暂停（用于误打断检测期间）。"""
        self._paused.set()
        try:
            import pygame
            if self._mixer_inited and pygame.mixer.get_init():
                pygame.mixer.music.pause()
        except Exception:
            pass

    def resume(self) -> None:
        """恢复播放（误打断恢复，从当前句继续；当前句若已停则从下一句）。"""
        self._paused.clear()
        try:
            import pygame
            if self._mixer_inited and pygame.mixer.get_init():
                pygame.mixer.music.unpause()
        except Exception:
            pass

    def is_busy(self) -> bool:
        try:
            import pygame
            return self._mixer_inited and pygame.mixer.music.get_busy()
        except Exception:
            return False

    # ----- 内部 -----
    def _ensure_mixer(self) -> None:
        if self._mixer_inited:
            return
        import pygame
        pygame.mixer.init()
        self._mixer_inited = True

    async def _synth_to_file(self, text: str, out: Path) -> None:
        import edge_tts
        c = edge_tts.Communicate(text=text, voice=self.voice)
        await c.save(str(out))

    def _loop(self) -> None:
        import pygame
        while not self._stop.is_set():
            try:
                item = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            if item is None:
                cb = self._on_finish
                self._on_finish = None
                if cb:
                    try: cb()
                    except Exception: pass
                continue

            sentence = item
            tmp = Path(tempfile.gettempdir()) / f"loona_tts_{os.getpid()}_{id(sentence)}.mp3"
            try:
                asyncio.run(self._synth_to_file(sentence, tmp))
            except Exception:
                continue

            if self._stop.is_set():
                try: tmp.unlink()
                except Exception: pass
                break

            try:
                self._ensure_mixer()
                pygame.mixer.music.load(str(tmp))
                pygame.mixer.music.play()
                self._current_file = tmp
                # 等播完，期间响应 stop / pause
                while pygame.mixer.music.get_busy() or self._paused.is_set():
                    if self._stop.is_set():
                        pygame.mixer.music.stop()
                        break
                    pygame.time.wait(60)
                pygame.mixer.music.unload()
            except Exception:
                pass
            finally:
                try: tmp.unlink()
                except Exception: pass
                self._current_file = None
