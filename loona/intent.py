"""多模态意图融合器。

输入信号：
  - vad_p:   语音活动概率 (0~1)
  - kws_p:   关键词最高分 (0~1)，命中显式唤醒词时给强 boost
  - face_p:  注意力模块送来的"用户朝向 Loona"分 (0~1)，未对接时默认 0.5
  - dist:    距离 (米)，远场降权
  - noise_p: 背景持续语音/电视音概率 (0~1)，扣分

输出 intent_score ∈ [0,1] + 触发判定（带迟滞）。

对应 PRD：
  应唤醒 P0 Case 1~4：朝向明确 + 在说话 → 高分
  应唤醒 P1 Case 5~6：朝向不全程明确，靠 KWS/语音延续承接
  不应唤醒 P0 Case 1~3：多人对话/电视 → noise_p 高 + face_p 低 → 不触发
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from collections import deque


@dataclass
class IntentConfig:
    w_vad: float = 0.35
    w_kws: float = 0.40
    w_face: float = 0.30
    w_mouth: float = 0.30
    w_noise: float = 0.50
    far_field_meter: float = 1.5    # 超过这个距离开始衰减
    enter_threshold: float = 0.55
    exit_threshold: float = 0.30
    enter_hold_ms: int = 200        # 持续超阈值多久才触发
    cooldown_ms: int = 1500         # 触发后冷却


@dataclass
class IntentSignals:
    vad_p: float = 0.0
    kws_p: float = 0.0
    face_p: float = 0.5             # 没有视觉对接时用 0.5 中性
    distance_m: float = 0.6
    noise_p: float = 0.0
    mouth_p: float = 0.0            # 嘴部运动幅度 (0~1)


class IntentFuser:
    def __init__(self, cfg: IntentConfig | None = None):
        self.cfg = cfg or IntentConfig()
        self._above_since: float | None = None
        self._last_trigger_ts: float = 0.0
        self._scores: deque[float] = deque(maxlen=50)  # 最近 ~4s 历史
        # 口型运动窗口：最近 ~1s 内的 mouth_p 历史（约 12 帧 @ 80ms）
        # 用于要求"持续"嘴部动作而非瞬时尖刺
        self._mouth_hist: deque[float] = deque(maxlen=12)

    def compute(self, sig: IntentSignals) -> float:
        c = self.cfg
        # 距离衰减：>1.5m 开始线性扣分
        dist_decay = 1.0
        if sig.distance_m > c.far_field_meter:
            dist_decay = max(0.2, 1.0 - 0.3 * (sig.distance_m - c.far_field_meter))

        # 没检测到任何人脸时（< 0.1），按"未知 = 0.5 中性"处理
        # 避免没出现在镜头里时被 face_p=0 强行拉低分数
        face_eff = sig.face_p if sig.face_p >= 0.1 else 0.5

        # KWS 命中给一个强 boost（>0.5 直接推高）
        kws_term = sig.kws_p * c.w_kws
        if sig.kws_p > 0.5:
            kws_term += 0.3  # 命中显式唤醒词的快捷通道

        # 多模态共谋：脸朝向 + 嘴动 + 在说话，加一个协同 boost
        co_bonus = 0.0
        if sig.face_p > 0.6 and sig.mouth_p > 0.4 and sig.vad_p > 0.4:
            co_bonus = 0.2

        score = (
            c.w_vad * sig.vad_p
            + kws_term
            + c.w_face * face_eff
            + c.w_mouth * sig.mouth_p
            + co_bonus
        ) * dist_decay
        score -= c.w_noise * sig.noise_p
        score = max(0.0, min(1.0, score))
        self._scores.append(score)
        return score

    def update_and_check(self, sig: IntentSignals) -> tuple[float, bool]:
        """返回 (intent_score, should_trigger)。带迟滞 + 冷却。

        语音必备 + 人脸加分：必须在说话或张嘴；人脸是融合分的重要一项但不强制。
        """
        score = self.compute(sig)
        now = time.time()
        c = self.cfg

        # 维护口型运动历史（最近 ~1s）
        self._mouth_hist.append(sig.mouth_p)

        if now - self._last_trigger_ts < c.cooldown_ms / 1000:
            self._above_since = None
            return score, False

        # 必须正在说话或嘴在动；并且口型必须有一定活跃度（避免纯语音误唤醒）
        # - 显式 KWS 命中可放宽口型要求
        has_voice = sig.vad_p >= 0.4 or sig.mouth_p >= 0.4
        kws_strong = sig.kws_p >= 0.5
        # 持续口型动作：要求近期且当下都在动嘴
        # - 最近 ~1s（12 帧）至少 3 帧 mouth_p ≥ 0.30（不是唯一老历史尖刺）
        # - 最近 ~0.5s（6 帧）至少 2 帧 mouth_p ≥ 0.30（当下仍在动嘴，避免静止人脸被旁人语音蹭发）
        mouth_active_frames = sum(1 for m in self._mouth_hist if m >= 0.30)
        recent_mouth_hist = list(self._mouth_hist)[-6:]
        mouth_active_recent = sum(1 for m in recent_mouth_hist if m >= 0.30)
        mouth_sustained = (mouth_active_frames >= 3) and (mouth_active_recent >= 2)
        # 通过条件：(KWS 强命中) 或 (有声 + 持续口型动作)
        gate_ok = kws_strong or (has_voice and mouth_sustained)

        if gate_ok and score >= c.enter_threshold:
            if self._above_since is None:
                self._above_since = now
            elif (now - self._above_since) * 1000 >= c.enter_hold_ms:
                self._above_since = None
                self._last_trigger_ts = now
                return score, True
        else:
            self._above_since = None
        return score, False

    def reset_cooldown(self) -> None:
        self._last_trigger_ts = 0.0
        self._above_since = None
