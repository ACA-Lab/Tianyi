# LEGO Minifig XL on MLU590

This SDXL LoRA renders the subject as a plastic minifigure. It runs at
strength 0.8 and adds `lego minifig of` before the description.

## Inference

From the repository root, run the [MLU590 image](../../../../dockerfiles/README.md).
The launcher downloads the [SDXL base](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0)
and the [LoRA](https://huggingface.co/nerijs/lego-minifig-xl/tree/bcc956d2e32379f9990305bb6f3c4ac7e6de0916).
It generates a 1024 × 1024 image with 50 Euler steps and guidance 7.5.

```bash
bash tianyi/platforms/MLU_590/lego_minifig_xl/run.sh \
    --prompt 'a botanist holding a fern' --seed 42 --output /outputs/lego_minifig_xl.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
and seeds 42–141. The MLU generates one image per prompt. The CPU scores
the images in the same container image.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model lego_minifig_xl
```
