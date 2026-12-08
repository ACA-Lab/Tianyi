# PCM SDXL four-step on MetaX C500

Phased Consistency Model (PCM) adapts SDXL for four-step text-to-image generation. Both runners use the same FP16 checkpoint and LoRA with 512 × 512 images, guidance 3 and DDIM timesteps 999, 749, 499 and 249. C500 enables MACA's A100-compatible random stream for the CUDA generator. [PCM weights](https://huggingface.co/wangfuyun/PCM_Weights/tree/39560fead4ce00f94db3cb8e93dd8fba90ec0be6) · [SDXL base](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/pcm_sdxl_normalcfg_4step/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/pcm_sdxl_normalcfg_4step/bench.png
```

The 100-prompt GenEval run scored **0.125** on C500 and **0.13125** on A100. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model pcm_sdxl_normalcfg_4step
```
