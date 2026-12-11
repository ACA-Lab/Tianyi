# Taiyi Stable Diffusion XL 3.5B on MLU590

Taiyi XL is an SDXL text-to-image model for Chinese and English prompts. The launcher downloads the [pinned Taiyi checkpoint](https://huggingface.co/IDEA-CCNL/Taiyi-Stable-Diffusion-XL-3.5B/tree/8ccffafc8b146b2edd3a9c18c3943b646234f1ab). The archived benchmark uses FP16, 512 × 512 images, 50 Euler steps, guidance 7.5 and CPU-generated noise.

```sh
bash tianyi/platforms/MLU_590/taiyi_sd_xl_3_5b/run.sh --prompt '雨后的青石小巷，摄影' --seed 42 --output /outputs/taiyi_xl.png
```

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model taiyi_sd_xl_3_5b
```

[GenEval](../../../../evaluation/geneval/README.md) generates 100 images and scores them on CPU.
