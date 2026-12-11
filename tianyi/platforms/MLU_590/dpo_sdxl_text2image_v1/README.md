# Diffusion-DPO SDXL on MLU590

Diffusion-DPO provides an SDXL UNet fine-tuned on image preferences. The launcher downloads the pinned [DPO UNet](https://huggingface.co/mhdang/dpo-sdxl-text2image-v1/tree/7dfa0df6c53ee22f3ac2b01e409c61aaf6bb36e7) and [SDXL base components](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c). Both GenEval runs used 512 × 512, 50 Euler steps, guidance 7.5 and seeded CPU noise. MLU preserves the archived FP16 projection rounding and FP32 VAE attention.

```sh
tianyi/platforms/MLU_590/dpo_sdxl_text2image_v1/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model dpo_sdxl_text2image_v1
```

[GenEval](../../../../evaluation/geneval/README.md) scores the first 100 prompts on CPU. The archived scores were 0.67500 on A100 and 0.69375 on MLU590.
