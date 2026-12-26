# Waifu Diffusion 1.5 Beta 2 on MLU590

Waifu Diffusion 1.5 Beta 2 is a Stable Diffusion checkpoint for anime illustrations. The launcher downloads the [pinned Diffusers checkpoint](https://huggingface.co/waifu-diffusion/wd-1-5-beta2/tree/e21f3ff25b90018dedfaf0ec5de3467811073df9). The archived GenEval run used FP16, 512 × 512 images, 50 requested PNDM steps, guidance 7.5 and seeded CPU noise. The MLU port uses the repaired FP16 GroupNorm path in the UNet and VAE.

```sh
tianyi/platforms/MLU_590/wd_1_5_beta2/run.sh --prompt 'An anime illustration of a library' --seed 42 --output /outputs/library.png
```

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model wd_1_5_beta2
```

[GenEval](../../../../evaluation/geneval/README.md) scores the first 100 prompts on CPU. The archived scores were 0.66250 on A100 and 0.63750 on MLU590.
