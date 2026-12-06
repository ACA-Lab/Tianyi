# FLUX Korea Palace LoRA on MLU590

This FLUX.1-dev LoRA is trained on Korean palace architecture. The MLU recipe runs T5-XXL in FP32 and casts its embeddings back to FP16 for denoising. It generates 1024 × 1024 images with 28 steps, guidance 3.5 and CPU-seeded noise. [FLUX.1-dev base](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev/summary) · [LoRA](https://huggingface.co/openfree/flux-lora-korea-palace/blob/9b6a824f5f1b62f97ad4ade0d3a285057b0f2b6c/flux-lora-korea-palace.safetensors)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the base model and adapter from the linked repositories. With the default output mount, this command writes `outputs/openfree_flux_korea_palace/sample.png`.

```sh
bash tianyi/platforms/MLU_590/openfree_flux_korea_palace/run.sh \
  --prompt 'a Korean palace courtyard after snowfall' --seed 42 --output /outputs/openfree_flux_korea_palace/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 retest with FP32 T5 scored **0.98125**, with 77/80 and 20/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model openfree_flux_korea_palace
```

Images, detector results and `geneval_metrics.json` go to `outputs/openfree_flux_korea_palace/geneval100-mlu590/`.
