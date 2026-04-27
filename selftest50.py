"""50-iteration self-test with per-mode latency stats.
Latency = (frame_idx_of_trigger * 80ms) - voice_start_ms.
"""
import json, wave, re, time
from pathlib import Path
import numpy as np
from loona.wake import WakeConfig, WakeGate, WakeSignals

FRAME = 1280
N_ITER = 50

try:
    from loona.wakeword import LoonaWakeWord
    KWS = LoonaWakeWord()
except Exception:
    KWS = None

def scenario_of(s):
    m = re.match(r"^([a-z][a-z0-9_]+?)_2026", s); return m.group(1) if m else "_legacy"

def load_sample(p):
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    with wave.open(str(p.with_suffix(".wav")), "rb") as wf:
        pcm = np.frombuffer(wf.readframes(99999), dtype=np.int16)
    return rows, pcm

_KWS_HIT_CACHE = {}
def kws_hits(p, rows, pcm):
    if KWS is None: return set()
    if p in _KWS_HIT_CACHE: return _KWS_HIT_CACHE[p]
    KWS._buf = np.zeros(0, dtype=np.int16); KWS._cooldown_samples = 0
    hits = []
    for i in range(len(rows)):
        seg = pcm[i*FRAME:(i+1)*FRAME]
        if len(seg) == 0: continue
        try:
            ok, _ = KWS.process_chunk(seg)
            if ok: hits.append(i)
        except Exception:
            pass
    s = set(hits); _KWS_HIT_CACHE[p] = s
    return s

def replay(p, rows, pcm, with_kws):
    cfg = WakeConfig()
    g = WakeGate(cfg)
    hits = kws_hits(p, rows, pcm) if with_kws else set()
    voice_start = -1
    for i, r in enumerate(rows):
        seg = pcm[i*FRAME:(i+1)*FRAME]
        if "rms" in r: rms = float(r["rms"])
        else:
            s = seg.astype(np.float32) / 32768
            rms = float(np.sqrt(np.mean(s**2) + 1e-12)) if len(s) > 0 else 0.0
        v = float(r.get("vad", 0.0))
        if rms < 0.030: v = 0.0
        elif rms >= 0.100: v = max(v, 0.5)
        if voice_start < 0 and v >= 0.30:
            voice_start = i
        kws_hit = "lo" if i in hits else ""
        st = g.step(WakeSignals(vad_p=v, face_p=float(r.get("face", 0.0)),
                                mouth_p=float(r.get("mouth", 0.0)), kws_hit=kws_hit))
        if st.triggered:
            return True, st.mode, i, voice_start
    return False, "", -1, voice_start

# ---- collect samples ----
ALL = []
for label in ["positive", "negative_other", "negative_offscreen",
              "negative_tv", "negative_silence", "negative_fp",
              "negative_in_view"]:
    d = Path("samples") / label
    if not d.exists(): continue
    for p in sorted(d.glob("*.jsonl")):
        ALL.append((label, scenario_of(p.stem), p))

DATA = {}
print(f"loading {len(ALL)} samples + KWS warmup...")
for lbl, scn, p in ALL:
    rows, pcm = load_sample(p)
    DATA[p] = (rows, pcm)
    if scn.startswith("c_kw"):
        kws_hits(p, rows, pcm)

print(f"\n=== {N_ITER}-iteration self-test ===")
iter_stats = []
sample_pass = {p: 0 for _, _, p in ALL}
sample_lat = {p: [] for _, _, p in ALL}     # absolute ms
sample_rel = {p: [] for _, _, p in ALL}     # relative-to-voice-start ms
sample_mode = {p: [] for _, _, p in ALL}
mode_lat = {}                                # mode -> [rel_ms,...]
t0 = time.time()
for it in range(1, N_ITER + 1):
    pos = neg = ph = nh = 0
    for lbl, scn, p in ALL:
        rows, pcm = DATA[p]
        ok, mode, i_fire, vs = replay(p, rows, pcm, with_kws=scn.startswith("c_kw"))
        if lbl == "positive":
            pos += 1; ph += int(ok)
        else:
            neg += 1; nh += int(ok)
        if ok:
            sample_pass[p] += 1
            sample_lat[p].append(i_fire * 80)
            if vs >= 0:
                rel = (i_fire - vs) * 80
                sample_rel[p].append(rel)
                mode_lat.setdefault(mode, []).append(rel)
            sample_mode[p].append(mode)
    tpr = ph / max(pos, 1) * 100
    fpr = nh / max(neg, 1) * 100
    iter_stats.append((tpr, fpr, ph, pos, nh, neg))

dt = time.time() - t0
tprs = [s[0] for s in iter_stats]; fprs = [s[1] for s in iter_stats]
print(f"elapsed: {dt:.1f}s ({dt/N_ITER:.2f}s/iter)")
print(f"TPR  mean={np.mean(tprs):.2f}%  std={np.std(tprs):.3f}%  min={min(tprs):.1f}% max={max(tprs):.1f}%")
print(f"FPR  mean={np.mean(fprs):.2f}%  std={np.std(fprs):.3f}%  min={min(fprs):.1f}% max={max(fprs):.1f}%")
det = "DETERMINISTIC" if np.std(tprs) < 1e-6 and np.std(fprs) < 1e-6 else "NON-DET"
print(f"stability: {det}")

print(f"\n=== latency per mode (relative to voice start, ms) ===")
for m in sorted(mode_lat):
    arr = np.array(mode_lat[m])
    print(f"  mode={m:3s}  n={len(arr):4d}  mean={arr.mean():4.0f}  med={np.median(arr):4.0f}  p25={np.percentile(arr,25):4.0f}  p75={np.percentile(arr,75):4.0f}  max={arr.max():4.0f}")

print(f"\n=== per-bucket fire rate + latency (relative ms) ===")
buckets = {}
for lbl, scn, p in ALL:
    buckets.setdefault((lbl, scn), []).append(p)
for (lbl, scn), files in sorted(buckets.items()):
    expect_fire = (lbl == "positive")
    rates, lats = [], []
    for f in files:
        cnt = sample_pass[f]; rates.append(cnt / N_ITER * 100)
        lats.extend(sample_rel[f])
    avg = np.mean(rates)
    icon = "OK" if (expect_fire and avg >= 70) or (not expect_fire and avg <= 20) else "!!"
    lat_str = f"lat med={int(np.median(lats))}ms" if lats else "lat n/a"
    print(f"  {icon} [{lbl:>20s}/{scn:<22s}] fire={avg:5.1f}% over {len(files)} | {lat_str}")

print(f"\n=== POSITIVE samples NOT firing ({N_ITER} runs) ===")
for lbl, scn, p in ALL:
    if lbl != "positive": continue
    if sample_pass[p] == 0:
        print(f"  miss  [{scn:>22s}] {p.stem}")

print(f"\n=== NEGATIVE samples FIRING ({N_ITER} runs) ===")
for lbl, scn, p in ALL:
    if lbl == "positive": continue
    if sample_pass[p] >= N_ITER * 0.5:
        modes = ",".join(sorted(set(sample_mode[p])))
        print(f"  FP    [{scn:>22s}] {p.stem}  ({sample_pass[p]}/{N_ITER}, modes={modes})")
