"""事件类型与事件总线。

后台多个生产者（音频/VAD/ASR/状态机）→ UI 消费者，统一通过 events.put / get。
"""
from __future__ import annotations

import queue
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Event:
    kind: str               # log | state | intent | vad | partial | final | speak | error | metric
    payload: Any = None
    ts: float = 0.0


class EventBus:
    def __init__(self, maxsize: int = 1000):
        self._q: queue.Queue[Event] = queue.Queue(maxsize=maxsize)

    def put(self, kind: str, payload: Any = None) -> None:
        try:
            import time
            self._q.put_nowait(Event(kind=kind, payload=payload, ts=time.time()))
        except queue.Full:
            pass  # UI 慢就丢日志，不阻塞主链路

    def get_nowait(self) -> Event | None:
        try:
            return self._q.get_nowait()
        except queue.Empty:
            return None

    def drain(self, max_items: int = 200) -> list[Event]:
        out: list[Event] = []
        for _ in range(max_items):
            ev = self.get_nowait()
            if ev is None:
                break
            out.append(ev)
        return out
