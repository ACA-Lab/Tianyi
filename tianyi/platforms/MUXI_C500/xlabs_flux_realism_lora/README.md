# XLabs FLUX Realism LoRA

XLabs Realism is a rank-16 LoRA that adapts FLUX.1-dev for photographic images. C500 and A100 use the native XLabs sampler with BF16, 20 steps, guidance 4.0 and a device random generator at 512 × 512. The autoencoder decodes in FP32. [Native sampler](https://github.com/XLabs-AI/x-flux/tree/9d9a348afa7ef3d4e09a0a40c67a349af9e28a88) · [LoRA weights](https://huggingface.co/XLabs-AI/flux-RealismLora/tree/1965e17d2e745fcbf8f4004bdbdf603421ef37a8)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads the weights from Hugging Face and ModelScope, including the 44.5 GB T5 checkpoint.

```sh
bash tianyi/platforms/MUXI_C500/xlabs_flux_realism_lora/run.sh \
  --prompt 'a portrait in soft afternoon light' --seed 42 --output /outputs/realism.png
```

The separate evaluator generates images for the frozen 100 prompts and scores them with GenEval. The archived scores were 0.75000 on C500 and 0.78750 on A100. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model xlabs_flux_realism_lora
```
