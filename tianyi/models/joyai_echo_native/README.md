# JoyAI-Echo

```sh
tianyi/models/joyai_echo_native/run.sh --prompt "A red bicycle rolls past a shop as a bell rings." --output /outputs/bicycle.mp4
python3 -m evaluation.vbench_t2v.evaluate --model joyai_echo_native
```

The native BF16 engine encodes the prompts first, releases the text encoder, then loads the generator and VAEs. The archived A100 run used the release checkpoint and eight-step schedule to produce 121 frames at 832 × 480 and 25 fps with an audio track. [Author code](https://github.com/jd-opensource/JoyAI-Echo/tree/072cd07c454a2d6bf66957dbf8ddb86cc958dbd7) · [Release weights](https://huggingface.co/jdopensource/JoyAI-Echo/tree/4187f9a53c6eff3a76c51e79bd27f70d10f7591b)

The 15-prompt run scored **0.6440753518754104** as the equal-weight mean of the 16 VBench visual dimensions. The benchmark measures the visual stream. [VBench protocol](../../../evaluation/vbench_t2v/README.md)
