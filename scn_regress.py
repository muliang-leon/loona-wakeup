"""按场景对全部样例做回归 (含 path C / KWS)."""
import json, wave, re
from pathlib import Path
import numpy as np
from loona.wake import WakeConfig, WakeGate, WakeSignals

FRAME = 1280

# 仅对带 c_kw_* 前缀的样例启用 KWS 重放 (其它路径无需 KWS)
try:
    from loona.wakeword import LoonaWakeWord
    KWS = LoonaWakeWord()
    print(f"[init] KWS templates={KWS.n_templates} threshold={KWS.threshold:.2f}")
except Exception as e:
    KWS = None
    print(f"[warn] KWS load failed: {e}")


def scenario_of(stem: str) -> str:
    m = re.match(r"^([a-z][a-z0-9_]+?)_2026", stem)
    return m.group(1) if m else "_legacy"


def replay(p: Path, with_kws: bool):
    """返回 (fired, mode, peak_rms)."""
    w = p.with_suffix(".wav")
    with wave.open(str(w), "rb") as wf:
        pcm = np.frombuffer(wf.readframes(99999), dtype=np.int16)
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    g = WakeGate(WakeConfig())
    if with_kws and KWS is not None:
        KWS._buf = np.zeros(0, dtype=np.int16)
        KWS._cooldown_samples = 0
    peak = 0.0
    for i, r in enumerate(rows):
        seg = pcm[i * FRAME:(i + 1) * FRAME]
        if "rms" in r:
            rms = float(r["rms"])
        else:
            s = seg.astype(np.float32) / 32768
            rms = float(np.sqrt(np.mean(s ** 2) + 1e-12)) if len(s) > 0 else 0.0
        if rms > peak:
            peak = rms
        v = float(r.get("vad", 0.0))
        if rms < 0.030:
            v = 0.0
        elif rms >= 0.100:
            v = max(v, 0.5)
        kws_hit = ""
        if with_kws and KWS is not None and len(seg) > 0:
            try:
                hit, dist = KWS.process_chunk(seg)
                if hit:
                    kws_hit = f"露娜(d={dist:.1f})"
            except Exception:
                pass
        s = g.step(WakeSignals(vad_p=v, face_p=float(r.get("face", 0.0)),
                               mouth_p=float(r.get("mouth", 0.0)),
                               kws_hit=kws_hit))
        if s.triggered:
            return True, s.mode, peak
    return False, "", peak


# 收集所有样本
buckets: dict[tuple[str, str], list[Path]] = {}  # (label_dir, scenario) -> [paths]
for label in ["positive", "negative_other", "negative_offscreen",
              "negative_tv", "negative_silence"]:
    d = Path("samples") / label
    if not d.exists():
        continue
    for p in sorted(d.glob("*.jsonl")):
        scn = scenario_of(p.stem)
        buckets.setdefault((label, scn), []).append(p)

# 按场景汇总
print("\n========== 按场景回归 ==========")
total_pos = total_pos_fire = 0
total_neg = total_neg_fire = 0
fp_list = []
fn_list = []

for (label, scn), files in sorted(buckets.items()):
    expect_fire = (label == "positive")
    is_kws_scn = scn.startswith("c_kw")
    fires = []
    modes_count = {}
    peaks = []
    for f in files:
        ok, mode, peak = replay(f, with_kws=is_kws_scn)
        fires.append(ok)
        peaks.append(peak)
        if ok:
            modes_count[mode] = modes_count.get(mode, 0) + 1
        if expect_fire and not ok:
            fn_list.append(f.stem)
        if (not expect_fire) and ok:
            fp_list.append(f"{f.stem}({mode})")
    n = len(files)
    fired = sum(fires)
    rate = fired / n if n else 0
    if expect_fire:
        total_pos += n; total_pos_fire += fired
    else:
        total_neg += n; total_neg_fire += fired
    icon = "✅" if (expect_fire and rate >= 0.7) or (not expect_fire and rate <= 0.2) else "⚠️"
    mode_str = " ".join(f"{k}:{v}" for k, v in sorted(modes_count.items())) or "-"
    avg_peak = np.mean(peaks) if peaks else 0
    print(f"  {icon} [{label:>20s}/{scn:<22s}] {fired}/{n} fired  "
          f"avg_peak={avg_peak:.3f}  modes=[{mode_str}]"
          f"{'  (with KWS)' if is_kws_scn else ''}")

print()
print(f"总正例: {total_pos_fire}/{total_pos} = {100*total_pos_fire/max(total_pos,1):.1f}% TPR")
print(f"总负例: {total_neg_fire}/{total_neg} = {100*total_neg_fire/max(total_neg,1):.1f}% FPR")
print(f"\nMISS 正例 ({len(fn_list)}): {fn_list}")
print(f"FP 负例 ({len(fp_list)}): {fp_list}")
