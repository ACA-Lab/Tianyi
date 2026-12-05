# JoyAI-Echo LTX 2.3 Surgical FP8

```sh
tianyi/models/joyai_echo_surgical/run.sh --prompt "a person swimming in ocean" --output /outputs/echo.mp4
python3 -m evaluation.vbench_t2v.evaluate --model joyai_echo_surgical
```

The archived run used one A100, the surgical FP8 checkpoint, and the full Gemma 3 12B IT encoder. ComfyUI generates 640 × 384 video at 24 fps with 33 frames and eight fixed DMD transitions. SaveVideo muxes the generated audio into the MP4. [Checkpoint](https://huggingface.co/joeygambino/joyai-echo-ltx23-echoVid-ltxAud-surgical/tree/b660e79258fe746b40abdfbb8f47cf10a9dae384) · [Multishot nodes and usage terms](https://github.com/jlucasmcrell/joyai-echo-multishot-patch/tree/7968f3be590fd19b4748f05e0d3cf7b31ada89da)

The 15 frozen VBench prompts scored **0.6212148184224928** across 16 video dimensions. The score covers one clip per prompt with one or two clips per dimension. [VBench protocol](../../../evaluation/vbench_t2v/README.md)
