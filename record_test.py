"""录 5 秒音频并保存为 test.wav，用来确认麦克风可用。"""
import sounddevice as sd
import scipy.io.wavfile as wav
import numpy as np

SAMPLE_RATE = 16000
DURATION = 5  # 秒
OUT_FILE = "test.wav"


def main() -> None:
    print(f"开始录音 {DURATION} 秒，请对着麦克风说话...")
    audio = sd.rec(
        int(DURATION * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="int16",
    )
    sd.wait()
    wav.write(OUT_FILE, SAMPLE_RATE, audio)

    peak = int(np.abs(audio).max())
    rms = float(np.sqrt(np.mean(audio.astype(np.float32) ** 2)))
    print(f"录音完成，已保存到 {OUT_FILE}")
    print(f"  峰值: {peak}    RMS: {rms:.0f}")
    if peak < 500:
        print("  ⚠️  音量很低，可能麦克风没收到声音，请检查设备/音量")
    else:
        print("  ✅  音量正常")
    print(f"\n用资源管理器双击 {OUT_FILE} 听一下，能听到自己的声音就 OK。")


if __name__ == "__main__":
    main()
