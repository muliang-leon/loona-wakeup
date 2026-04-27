"""多模态同步唤醒门 (双窗口 / 双触发路径)。

设计目标 — 覆盖 8 类对话场景:
    P0:
      Case 1  全程面向 → 路径 A 短窗口同步触发
      Case 2  中途短暂偏头 → 短窗口 face 仅要求 ≥50%, 而非全程
      Case 3  2~5 字短句 → voice_min / mouth_min 放宽到 ~240ms
      Case 4  多人场景, 目标用户面向 → sync 必须是『voice ∩ mouth 同帧』 +
                                       face_min 锁定『镜头里有人』
    P1:
      Case 5  边做事边说, 朝向断续 → 短窗口模式仍能命中
      Case 6  先看屏幕, 后转向     → 触发只看『最近 1s』, 前半段不影响
      Case 7  多人, 朝向不完整     → 同 5/6
      Case 8  说完后才等回复       → 路径 B (long-window post-speech gaze)


输入 (每 80ms 一帧):
    vad_p   ∈[0,1]  人声概率
    face_p  ∈[0,1]  人脸朝向 / 居中分
    mouth_p ∈[0,1]  嘴部运动幅度

输出: WakeStats
    triggered=True 表示该帧触发, mode 标识哪条路径命中。

路径 A — 短窗口同步爆发 (覆盖 P0 1-4 + P1 5-7):
    在最近 short_window 帧 (~960ms) 内, 同时满足:
      voice_frames     >= short_voice_min
      face_frames      >= short_face_min
      mouth_frames     >= short_mouth_min
      sync_frames      >= short_sync_min        voice & mouth 同帧
      sync_ratio       >= short_sync_ratio_min  排除旁人/电视

路径 B — 后置注视等待响应 (覆盖 P1 Case 8):
    在长窗口 long_window 帧 (~3.2s) 内:
      voice_frames(总) >= long_voice_min        近 3s 有过明确语音段
      sync_frames(总)  >= long_sync_min         且确实和嘴动同步过
      最近 long_silence_recent 帧 (~320ms) 完全无人声 (说完了)
      最近 long_face_recent  帧 (~480ms) 中至少 long_face_recent_min 帧 face 高 (在等)

触发后 cooldown_ms 内不再重复触发, 并清空窗口。
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Tuple


@dataclass
class WakeConfig:
    # ----- 单帧门限 -----
    voice_th: float = 0.35          # VAD 人声门 (0.30→0.35, 小幅压 FP)
    face_th: float = 0.30
    mouth_th: float = 0.20          # 嘴动门 (反哼歌, 0.18→0.20)

    # ----- 路径 A: 短窗口同步爆发 -----
    short_window: int = 6           # ~480ms (12→6, 更快响应短句)
    short_voice_min: int = 3        # 至少 3 帧 (~240ms) 真人声
    short_face_min: int = 3         # 6 帧窗至少 3 帧面向
    short_mouth_min: int = 2        # 至少 2 帧嘴动 (3→2, 配合更短窗)
    short_sync_min: int = 2         # voice ∩ mouth 同帧 ≥ 2 (短句友好, 反哼由 std 检查兜底)
    short_sync_ratio_min: float = 0.40  # 同步占比 ≥ 40% (0.45→0.40)
    short_sync_run_min: int = 1     # 连续 ≥ 1 帧 v+m 同帧 (放宽: 短句单脉冲也允许)

    # ----- 路径 B: 后置注视 (Case 8) -----
    long_window: int = 28           # ~2.24s (40→28, 更快 D 路径)
    long_min_fill: int = 10         # 累计 ≥ ~800ms 即开始判定 (12→10)
    long_voice_min: int = 8         # 累计 ≥ 640ms 人声 (10→8)
    long_sync_min: int = 3          # 同步过 ≥ 3 帧 (anti-chew 接管 FP 后从 4 降回 3, +0.7% TPR)
    long_silence_recent: int = 6    # 最近 ~480ms 完全静音 (压 TV 连续语音)
    long_face_recent: int = 6       # 最近 ~480ms 面部检查窗口
    long_face_recent_min: int = 5   # 这 6 帧里至少 5 帧 face_high (修复原 bug: 7→5)

    # ----- 路径 B2: "先说→再看" 顺序唤醒 (在新数据集上重启用, +0.7% TPR 0 FPR) -----
    # 原场景: 用户先盲说 (镜头外或侧脸), 然后把脸凑到摄像头前等反馈.
    b2_voice_min: int = 8
    b2_mouth_min: int = 5
    b2_sync_max: int = 3
    b2_pre_voice_min: int = 3
    b2_pre_voice_max: int = 12
    b2_post_mouth_min: int = 3
    # 还要求 post_mouth * 2 >= voice_f  (mouth 持续时间不短于 voice 的一半, 区分"顺便一瞥" vs "真的在等")

    # ----- 路径 D: 嘴部检测失效兜底 (Haar 在远/侧脸/光照下的盲点) -----
    # 经验: 当 Haar 嘴部 ROI 找不到时, mouth 信号几乎全 0, 但 voice 帧很多.
    # 这类样本 (a_short/a_tilt/a_mid 远离/侧脸说话) 走 A/B/B2 全部失败.
    # 触发条件: 长窗口内累计 voice >= d_voice_min, 累计 face >= d_face_min,
    # 末尾 face 注视稳定, 末尾静音, 且 raw mouth 平均极低 (=mouth 探测器死).
    # raw mouth 平均极低这一条可以排除 negative_in_view (TV/嚼东西) 等场景.
    d_voice_min: int = 5           # 长窗口累计 voice 帧 (~400ms, 6→5)
    d_face_min: int = 3            # 长窗口累计 face 帧 (~240ms, 5→3, 远/侧脸 face 检出率低)
    d_face_recent_min: int = 4     # 最近 480ms 至少 4 帧 face 高 (5→4)
    d_silence_recent_max: int = 1  # 最近 480ms voice 帧 <= 1 (说完了)
    d_max_mouth_mean: float = 0.03 # raw mouth 长窗口均值 <= 此值 (=mouth 探测器死, 0.05→0.03)

    # ----- 嘴部信号平滑 -----
    # 新摄像头算法产生稀疏脉冲 (单帧 0.5 后立即归零), 用衰减保持把单脉冲铺开
    # 到 ~3 帧, 让 sync_min 容易满足.
    mouth_hold_decay: float = 0.75  # mouth_p_hold = max(mouth_p, decay * prev)
    # 0.75 比 0.55 在 mouth 信号稀疏的远/侧脸场景更友好 (TPR 34.5→36.7%)

    # ----- 反哼歌 (anti-humming) -----
    # 哼歌产生持续且均匀的嘴部动作 (闭嘴振动), 而说话产生脉冲状波动.
    # 路径 A 触发后，计算“sync 帧上的 mouth_hold 标准差”, 过低则否决.
    # 设为 0 可关闭此检查.
    a_anti_hum_std_min: float = 0.10

    # ----- 反"持续嘴动" (anti-chew/talking-to-others) -----
    # 用户长时间在镜头前讲话/吃东西/读书, 嘴部 raw 信号几乎一直高位 (mean>=0.7),
    # 而真唤醒短句的 mean_mouth 通常 <=0.5 (实验表明完全分离).
    # 在长窗口内, 若 raw mouth 平均值 >= 阈值 -> 否决路径 A/B/B2.
    # 设阈值为 1.0 关闭此检查.
    a_anti_chew_mean_mouth_max: float = 0.40

    # ----- 反"持续嘴动 + 语音稀少" (anti-mumble/silent-talking/idle-stare) -----
    # 当用户对着镜头长时间嘴动但语音密度很低 (例: 嚼东西/咳嗽/对着镜头小声嘟囔/
    # 哼歌/张嘴呼吸), mouth_active / voice_active 比值会显著高于真唤醒.
    # 实测: fp_realtime ratio 中位 ~3.4, TP realtime ~1.6, TP a_near ~0.2.
    # 仅在长窗口已填满 >= anti_idle_min_window 帧时启用.
    # 设 ratio = 1e9 关闭此检查.
    a_anti_idle_ratio_max: float = 3.0
    a_anti_idle_mouth_min: float = 0.40
    a_anti_idle_min_window: int = 14

    # ----- 共用 -----
    cooldown_ms: int = 1500


@dataclass
class WakeSignals:
    vad_p: float = 0.0
    face_p: float = 0.0
    mouth_p: float = 0.0
    kws_hit: str = ""     # 关键词命中文本 (“露娜”/“loona”…); 空 = 未命中


@dataclass
class WakeStats:
    # 短窗口
    voice_f: int = 0
    face_f: int = 0
    mouth_f: int = 0
    sync_f: int = 0
    sync_ratio: float = 0.0
    # 长窗口
    long_voice_f: int = 0
    long_sync_f: int = 0
    recent_voice_f: int = 0
    recent_face_f: int = 0
    # 触发
    triggered: bool = False
    mode: str = ""              # "A" | "B" | "B2" | "C" | ""
    kws_hit: str = ""
    cooling_down: bool = False


# 窗口元素: (voice_high, face_high, mouth_high)
_WinItem = Tuple[bool, bool, bool]


class WakeGate:
    def __init__(self, cfg: WakeConfig | None = None):
        self.cfg = cfg or WakeConfig()
        self._win: Deque[_WinItem] = deque(maxlen=self.cfg.long_window)
        # 平行保存 mouth_hold 连续值, 用于反哼歌 std 检查
        self._mhold_win: Deque[float] = deque(maxlen=self.cfg.long_window)
        # 平行保存 raw mouth_p, 用于反"持续嘴动" (anti-chew) 检查
        self._mraw_win: Deque[float] = deque(maxlen=self.cfg.long_window)
        self._last_trigger_ts: float = 0.0
        self._mouth_hold: float = 0.0   # 衰减保持过的 mouth_p

    def reset(self) -> None:
        self._win.clear()
        self._mhold_win.clear()
        self._mraw_win.clear()
        self._last_trigger_ts = 0.0
        self._mouth_hold = 0.0

    def step(self, sig: WakeSignals) -> WakeStats:
        c = self.cfg
        # mouth 衰减保持: 单帧脉冲 -> 持续 ~3 帧, 抵消摄像头帧间稀疏
        self._mouth_hold = max(sig.mouth_p, c.mouth_hold_decay * self._mouth_hold)
        v = sig.vad_p   >= c.voice_th
        f = sig.face_p  >= c.face_th
        m = self._mouth_hold >= c.mouth_th
        self._win.append((v, f, m))
        self._mhold_win.append(self._mouth_hold)
        self._mraw_win.append(float(sig.mouth_p))

        now = time.time()
        cooling = (now - self._last_trigger_ts) * 1000 < c.cooldown_ms

        # ----- 短窗口 -----
        short = list(self._win)[-c.short_window:]
        s_voice = sum(1 for x in short if x[0])
        s_face  = sum(1 for x in short if x[1])
        s_mouth = sum(1 for x in short if x[2])
        s_sync  = sum(1 for x in short if x[0] and x[2])
        s_ratio = s_sync / max(s_voice, s_mouth, 1)
        # 最长连续 voice+mouth 同帧段
        s_run = 0
        cur = 0
        for x in short:
            if x[0] and x[2]:
                cur += 1
                if cur > s_run:
                    s_run = cur
            else:
                cur = 0

        # ----- 长窗口 -----
        long = list(self._win)
        l_voice = sum(1 for x in long if x[0])
        l_sync  = sum(1 for x in long if x[0] and x[2])
        recent_v_n = c.long_silence_recent
        recent_f_n = c.long_face_recent
        recent_v_voice = (sum(1 for x in long[-recent_v_n:] if x[0])
                          if len(long) >= recent_v_n else recent_v_n)
        recent_f_face = (sum(1 for x in long[-recent_f_n:] if x[1])
                         if len(long) >= recent_f_n else 0)

        mode = ""
        triggered = False
        # 反"持续嘴动" (anti-chew) 全局否决: long 窗口内 raw mouth 平均若极高,
        # 视为"在镜头前自顾说话/嚼东西/读书/打哈欠", 抑制 A/B/B2 (路径 C 关键词
        # 不受影响, 因为关键词命中本身已是强信号).
        # 至少 short_window 帧才检查, 让冷启动的快速触发也能被覆盖.
        veto_chew = False
        if (c.a_anti_chew_mean_mouth_max < 1.0
                and len(self._mraw_win) >= c.short_window):
            mean_mraw = sum(self._mraw_win) / len(self._mraw_win)
            if mean_mraw >= c.a_anti_chew_mean_mouth_max:
                veto_chew = True
        # 反"持续嘴动 + 语音稀少" (anti-idle-mumble) 否决: 长窗口已积累足够帧时,
        # 若 mouth_active / voice_active 比值过高 (用户嘴动多但说话少) -> 抑制.
        veto_idle = False
        if (c.a_anti_idle_ratio_max < 1e8
                and len(self._win) >= c.a_anti_idle_min_window):
            m_active_n = sum(1 for x in long if x[2])
            v_active_n = sum(1 for x in long if x[0])
            n_long = len(long)
            m_act_ratio = m_active_n / n_long
            v_act_ratio = v_active_n / n_long
            ratio = m_act_ratio / max(v_act_ratio, 0.01)
            if (m_act_ratio >= c.a_anti_idle_mouth_min
                    and ratio >= c.a_anti_idle_ratio_max):
                veto_idle = True
        if not cooling:
            # 路径 C — 关键词 “露娜/Loona” 直接触发, 不要求 face
            if sig.kws_hit:
                triggered = True
                mode = "C"
            elif veto_chew or veto_idle:
                pass  # 全局抑制非关键词唤醒
            elif (len(short) >= c.short_window
                    and s_voice >= c.short_voice_min
                    and s_face  >= c.short_face_min
                    and s_mouth >= c.short_mouth_min
                    and s_sync  >= c.short_sync_min
                    and s_run   >= c.short_sync_run_min
                    and s_ratio >= c.short_sync_ratio_min):
                # 反哼歌检查: sync 帧上 mouth_hold 的标准差必须足够大
                # (哼歌=均匀闭嘴振动 → std 近于 0; 说话=张合脉冲 → std 较大)
                if c.a_anti_hum_std_min > 0:
                    short_mh = list(self._mhold_win)[-c.short_window:]
                    sync_vals = [short_mh[k] for k, x in enumerate(short)
                                 if x[0] and x[2]]
                    if len(sync_vals) >= 2:
                        import statistics as _st
                        if _st.pstdev(sync_vals) < c.a_anti_hum_std_min:
                            pass  # vetoed: humming pattern
                        else:
                            triggered = True; mode = "A"
                    else:
                        triggered = True; mode = "A"
                else:
                    triggered = True; mode = "A"
            elif (len(long) >= c.long_min_fill
                    and l_voice >= c.long_voice_min
                    and l_sync  >= c.long_sync_min
                    and recent_v_voice <= 0
                    and recent_f_face >= c.long_face_recent_min):
                triggered = True
                mode = "B"
            else:
                # 路径 B2: 先说→再看 (voice 前段, mouth 后段, 几乎不重叠)
                n = len(long)
                if n >= c.long_min_fill:
                    half = n // 2
                    pre = long[:half]
                    post = long[half:]
                    pre_v = sum(1 for x in pre if x[0])
                    post_m = sum(1 for x in post if x[2])
                    l_mouth = sum(1 for x in long if x[2])
                    if (l_voice >= c.b2_voice_min
                            and l_mouth >= c.b2_mouth_min
                            and l_sync <= c.b2_sync_max
                            and c.b2_pre_voice_min <= pre_v <= c.b2_pre_voice_max
                            and post_m >= c.b2_post_mouth_min
                            and post_m * 2 >= l_voice
                            and recent_v_voice <= 0
                            and recent_f_face >= c.long_face_recent_min):
                        triggered = True
                        mode = "B2"
                # 路径 D: 嘴部探测器失效兜底 (远/侧脸说话 mouth 全 0 但 voice/face 充足)
                if not triggered and len(long) >= c.long_min_fill:
                    l_face = sum(1 for x in long if x[1])
                    if (l_voice >= c.d_voice_min
                            and l_face >= c.d_face_min
                            and recent_v_voice <= c.d_silence_recent_max
                            and recent_f_face >= c.d_face_recent_min):
                        # 关键判别: raw mouth 平均极低 (=mouth 探测器死, 不是嚼东西)
                        if len(self._mraw_win) > 0:
                            mean_mraw = sum(self._mraw_win) / len(self._mraw_win)
                            if mean_mraw <= c.d_max_mouth_mean:
                                triggered = True
                                mode = "D"

        if triggered:
            self._last_trigger_ts = now
            self._win.clear()
            self._mhold_win.clear()
            self._mraw_win.clear()

        return WakeStats(
            voice_f=s_voice, face_f=s_face, mouth_f=s_mouth,
            sync_f=s_sync, sync_ratio=s_ratio,
            long_voice_f=l_voice, long_sync_f=l_sync,
            recent_voice_f=recent_v_voice, recent_face_f=recent_f_face,
            triggered=triggered, mode=mode, kws_hit=sig.kws_hit,
            cooling_down=cooling,
        )
