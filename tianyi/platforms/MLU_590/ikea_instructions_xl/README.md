# IKEA Instructions XL on MLU590

This SDXL LoRA draws text prompts as black-and-white furniture assembly illustrations. The runner applies the adapter at scale 1.0 to SDXL 1.0 in FP16. It generates 512 × 512 images with 50 Euler steps, guidance 7.5 and CPU-seeded noise. [SDXL base](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/462165984030d82259a11f4367a4eed129e94a7b) · [LoRA](https://huggingface.co/ostris/ikea-instructions-lora-sdxl/blob/2d52c237188a9d16a543ffc5808a44664f39fa4e/ikea_instructions_xl_v1_5.safetensors)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the base model and adapter from the linked repositories. With the default output mount, this command writes `outputs/ikea_instructions_xl/sample.png`.

```sh
bash tianyi/platforms/MLU_590/ikea_instructions_xl/run.sh \
  --prompt 'an assembly diagram for a small wooden bookshelf' --seed 42 --output /outputs/ikea_instructions_xl/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.51875**, with 51/80 and 8/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model ikea_instructions_xl
```

Images, detector results and `geneval_metrics.json` go to `outputs/ikea_instructions_xl/geneval100-mlu590/`.
