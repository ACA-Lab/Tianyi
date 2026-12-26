# Heartsync FLUX LoRA on MLU590

Heartsync is a text-to-image LoRA for [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev).
The launcher downloads the pinned base and [adapter](https://huggingface.co/Heartsync/Flux-NSFW-uncensored/tree/328160f16bc4072cf2bb7ee162d77f3b9b5f786c) and applies the LoRA at weight 1.0.
The GenEval settings use 1024 × 1024 images, 28 steps, guidance 3.5 and seeded CPU noise. Inference runs on the MLU with FP16 denoising and FP32 VAE decoding.

```sh
tianyi/platforms/MLU_590/heartsync_flux_lora/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model heartsync_flux_lora
```

[GenEval](../../../../evaluation/geneval/README.md) scores the first 100 prompts on CPU. The archived A100 and MLU590 runs both scored 0.8875.
