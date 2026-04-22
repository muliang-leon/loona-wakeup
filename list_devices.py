"""列出系统所有音频设备，帮助选择要用的麦克风。"""
import sounddevice as sd


def main() -> None:
    print("=" * 70)
    print("音频设备列表（带 [in] 的是输入设备 = 麦克风）")
    print("=" * 70)
    devices = sd.query_devices()
    default_in = sd.default.device[0]
    for idx, d in enumerate(devices):
        is_input = d["max_input_channels"] > 0
        tag = "[in]" if is_input else "    "
        star = " *默认*" if idx == default_in else ""
        print(f"  {idx:>2}  {tag}  {d['name']:<50}  "
              f"{int(d['default_samplerate'])}Hz{star}")
    print("=" * 70)
    print(f"\n默认输入设备编号: {default_in}")
    print("把要用的编号填到 config.yaml 的 audio.device 字段（null = 用默认）")


if __name__ == "__main__":
    main()
