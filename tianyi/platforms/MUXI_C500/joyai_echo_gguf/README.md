# JoyAI-Echo GGUF on MetaX C500

[JoyAI-Echo](https://huggingface.co/realrebelai/JoyAI-Echo_GGUF)
generates video and audio from a text prompt. The [A100 workflow](../../../models/joyai_echo_gguf/workflow.json)
uses a Q4_K_M diffusion transformer and a Q8_0 Gemma encoder. Each clip
has 25 frames at 768 × 512 and 24 fps. Both platforms pass 24 kHz to
the audio node. The vocoder outputs a 48 kHz soundtrack.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned render node. The first run
downloads the six files in the [model configuration](../../../models/joyai_echo_gguf/config.json).

```sh
tianyi/platforms/MUXI_C500/joyai_echo_gguf/run.sh \
  --prompt "a person swimming in ocean" --seed 42 --output /outputs/echo.mp4
```

[VBench](../../../../evaluation/vbench_t2v/README.md) scores only the video
for the same 15 prompts and seeds 42–56. The CPU evaluator averaged
0.60816 on C500 and 0.61071 on A100 over 16 dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model joyai_echo_gguf
```
