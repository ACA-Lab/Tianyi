# FLUX Logo Design LoRA on MLU590

This FLUX.1-dev LoRA generates logo concepts from text. The MLU recipe runs T5-XXL in FP32 and casts its embeddings back to FP16 for denoising. It generates 1024 × 1024 images with 28 steps, guidance 3.5 and CPU-seeded noise. [FLUX.1-dev base](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev/summary) · [LoRA](https://huggingface.co/prithivMLmods/Logo-Design-Flux-LoRA/blob/307814a5744708c566eb4f66cee10f7a7a5ed7dc/Logo-design.safetensors)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the base model and adapter from the linked repositories. With the default output mount, this command writes `outputs/prithiv_flux_logo_design/sample.png`.

```sh
bash tianyi/platforms/MLU_590/prithiv_flux_logo_design/run.sh \
  --prompt 'a simple logo of a mountain and a crescent moon' --seed 42 --output /outputs/prithiv_flux_logo_design/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 retest with FP32 T5 scored **0.88750**, with 78/80 and 16/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model prithiv_flux_logo_design
```

Images, detector results and `geneval_metrics.json` go to `outputs/prithiv_flux_logo_design/geneval100-mlu590/`.
