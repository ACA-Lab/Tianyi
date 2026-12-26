# Diffusion-DPO SDXL on MLU590

[Diffusion-DPO](https://huggingface.co/mhdang/dpo-sdxl-text2image-v1) replaces the U-Net in [SDXL Base 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) with one trained on image preferences. The launcher downloads both checkpoints from Hugging Face.

## Inference

The sampler uses 50 Euler steps and guidance 5. The pipeline generates at 1024 × 1024, decodes in FP32 and resizes the image to 512 × 512.

```sh
bash tianyi/platforms/MLU_590/dpo_sdxl_text2image_v1/run.sh \
    --prompt 'a photo of a red bench by a lake' --seed 42 --output /outputs/bench.png
```

## Evaluation

GenEval uses the same resize for the first 100 prompts with CPU seeds 42–141. The scorer averages the single-object and two-object accuracies.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model dpo_sdxl_text2image_v1
```
