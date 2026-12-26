# LTX-2.3 90s Animation on MetaX C500

The 90s Animation LoRA gives LTX-2.3 a hand-drawn animation style. The workflow
generates 17 frames with audio at 576 × 320 and 24 fps. It uses eight Euler
ancestral CFG++ steps, CFG 4 and a style LoRA strength of 1. The denoiser
runs in BF16 and both VAEs decode in FP32 on the CPU.

With the shared C500 image and an allocated render node, run from the
repository root.

```sh
tianyi/platforms/MUXI_C500/ltx23_90s_animation/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 \
  --output /outputs/ltx23_90s_animation/sample.mp4
```

The launcher downloads the public weights on first use.
[Style LoRA](https://huggingface.co/vrgamedevgirl84/LTX_2.3_90s_Animation_Style_LoRa/tree/ae2db254afa656ce7843cacd0930d5e82ea03f0f) · [LTX-2.3](https://huggingface.co/Lightricks/LTX-2.3) · [Gemma text encoder](https://huggingface.co/Comfy-Org/ltx-2)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltx23_90s_animation
```

The evaluator generates one clip per frozen VBench prompt and averages
the 16 T2V dimensions. [Evaluation](../../../../evaluation/vbench_t2v/README.md)
