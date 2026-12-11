# JoyAI-Echo on MetaX C500

JoyAI-Echo generates video and audio together from a text prompt. It encodes
the prompts with Gemma before loading the video generator and VAEs. The shared
A100 inference configuration uses BF16 and eight denoising steps to generate
121 frames at 832 × 480 and 25 fps.
[Author code](https://github.com/jd-opensource/JoyAI-Echo/tree/072cd07c454a2d6bf66957dbf8ddb86cc958dbd7) ·
[Release weights](https://huggingface.co/jdopensource/JoyAI-Echo/tree/4187f9a53c6eff3a76c51e79bd27f70d10f7591b) ·
[Text encoder](https://modelscope.cn/models/google/gemma-3-12b-it)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned card's render node.

```sh
tianyi/platforms/MUXI_C500/joyai_echo_native/run.sh \
  --prompt 'A red bicycle rolls past a shop as a bell rings.' \
  --seed 42 --output /outputs/bicycle.mp4
```

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) scores the visual
stream on CPU across 16 dimensions. It uses the same 15 prompts and seeds
42–56 as A100.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model joyai_echo_native
```
