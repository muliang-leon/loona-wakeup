"""LLM 客户端：默认 Pollinations 免 Key，支持切换 OpenAI 兼容流式。

接口：
  reply_stream(user_text) -> Iterable[str]   # 增量句子（按句号/换行切）
  reply(user_text) -> str                     # 一次性
"""
from __future__ import annotations

import re
import urllib.parse
import urllib.request
from typing import Iterable, List, Tuple, Optional

DEFAULT_SYSTEM = (
    "你是 Loona，一只活泼可爱的桌面陪伴小机器人。"
    "请用轻松、口语化的中文简短回答；除非用户需要长篇解释，否则不超过两句话。"
)

# 句子切分（按中文标点）
_SENT_RE = re.compile(r"[^。！？!?\n]+[。！？!?\n]?")


def _fallback(user_text: str) -> str:
    table = {
        "你好": "你好呀！我是 Loona！",
        "你是谁": "我是 Loona，你的桌面小伙伴！",
        "再见": "拜拜，下次再聊！",
        "谢谢": "不客气~ 随时找我！",
    }
    for k, v in table.items():
        if k in user_text:
            return v
    return f"嗯，你说的是「{user_text}」对吧？我还在学习中哦~"


def reply(user_text: str, system: str = DEFAULT_SYSTEM, timeout: float = 8.0,
          history: Optional[List[Tuple[str, str]]] = None) -> str:
    if not user_text.strip():
        return "我没听清楚，再说一遍好不好？"
    try:
        # 拼接多轮上下文（只保留最近 6 轮）
        hist_lines: list[str] = []
        if history:
            for u, a in history[-6:]:
                if u:
                    hist_lines.append(f"用户: {u}")
                if a:
                    hist_lines.append(f"Loona: {a}")
        hist_str = ("\n".join(hist_lines) + "\n") if hist_lines else ""
        prompt = f"{system}\n\n{hist_str}用户: {user_text}\nLoona:"
        url = "https://text.pollinations.ai/" + urllib.parse.quote(prompt)
        req = urllib.request.Request(url, headers={"User-Agent": "loona-wakeup/2.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read().decode("utf-8", errors="ignore").strip()
        if data and len(data) < 800:
            return data
    except Exception:
        pass
    return _fallback(user_text)


def reply_stream(user_text: str, system: str = DEFAULT_SYSTEM,
                 timeout: float = 8.0,
                 history: Optional[List[Tuple[str, str]]] = None) -> Iterable[str]:
    """伪流式：拿到完整回复后按句切，逐句 yield。
    （Pollinations 不提供 SSE；后期换 OpenAI 流式时改这里即可。）
    """
    full = reply(user_text, system=system, timeout=timeout, history=history)
    for m in _SENT_RE.finditer(full):
        s = m.group(0).strip()
        if s:
            yield s
