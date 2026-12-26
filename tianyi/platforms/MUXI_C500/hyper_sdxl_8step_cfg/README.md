# Hyper-SD 8-step CFG LoRA on MetaX C500

Hyper-SD applies a distilled LoRA to SDXL for shorter text-to-image sampling. The C500 and A100 runs use 768 × 768 images, FP16, Euler sampling for eight steps, guidance 5 and adapter scale 1. The C500 runner enables MACA's A100-compatible random stream for the CUDA generator. [Adapter](https://huggingface.co/ByteDance/Hyper-SD/tree/bc08d970a87c74c71209491d64e3525845698863) · [SDXL base](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c) · [Sampling settings](../../../models/hyper_sdxl_8step_cfg/config.json)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/hyper_sdxl_8step_cfg/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/hyper_sdxl_8step_cfg/bench.png
```

The 100-prompt GenEval run scored **0.5625** on C500 and **0.575** on A100. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model hyper_sdxl_8step_cfg
```
