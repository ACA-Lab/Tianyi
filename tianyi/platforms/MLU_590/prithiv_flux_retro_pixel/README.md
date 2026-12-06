# FLUX Retro Pixel LoRA on MLU590

This FLUX.1-dev LoRA generates illustrations in a retro pixel-art style. The MLU recipe applies the adapter to FLUX.1-dev in FP16. It generates 1024 × 1024 images with 28 steps, guidance 3.5 and CPU-seeded noise. [FLUX.1-dev base](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev/summary) · [LoRA](https://huggingface.co/prithivMLmods/Retro-Pixel-Flux-LoRA/blob/fd15150d154c9cf2ab68ce30dca7ee6c05729578/Retro-Pixel.safetensors)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the base model and adapter from the linked repositories. With the default output mount, this command writes `outputs/prithiv_flux_retro_pixel/sample.png`.

```sh
bash tianyi/platforms/MLU_590/prithiv_flux_retro_pixel/run.sh \
  --prompt 'pixel art of a bicycle beside an orange vending machine' --seed 42 --output /outputs/prithiv_flux_retro_pixel/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.87500**, with 76/80 and 16/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model prithiv_flux_retro_pixel
```

Images, detector results and `geneval_metrics.json` go to `outputs/prithiv_flux_retro_pixel/geneval100-mlu590/`.
