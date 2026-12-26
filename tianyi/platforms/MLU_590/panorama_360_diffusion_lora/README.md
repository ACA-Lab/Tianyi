# 360 Diffusion LoRA on MLU590

This Stable Diffusion 1.5 adapter generates equirectangular panoramas. The launcher fetches the pinned SD 1.5 checkpoint and [author weights](https://huggingface.co/ProGamerGov/360-Diffusion-LoRA-sd-v1-5/tree/7e572bfa4b8590327ce6afca2dd41fa054ee7025). It uses FP16, PNDM with 50 requested steps, and CLIP skip 2. The command below uses the 512 × 512 settings from the GenEval run.

```sh
bash tianyi/platforms/MLU_590/panorama_360_diffusion_lora/run.sh --prompt 'A 360 degree equirectangular panorama of a mountain village' --seed 42 --output /outputs/panorama.png
```

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model panorama_360_diffusion_lora
```

[GenEval](../../../../evaluation/geneval/README.md) generates 100 images and scores them on CPU.
