# FLUX Paper Cutout Style on MLU590

Paper Cutout Style is a FLUX.1-dev LoRA for illustrations with layered paper shapes. The MLU recipe applies the adapter to FLUX.1-dev in FP16. It generates 1024 × 1024 images with 28 steps, guidance 3.5 and CPU-seeded noise. [FLUX.1-dev base](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev/summary) · [LoRA](https://huggingface.co/Norod78/Flux_1_Dev_LoRA_Paper-Cutout-Style/blob/5cdd7ac47ad1b99f705ac2a03a39d480d34abb5d/Flux_1_Dev_LoRA_Paper-Cutout-Style.safetensors)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the base model and adapter from the linked repositories. With the default output mount, this command writes `outputs/flux_paper_cutout_style/sample.png`.

```sh
bash tianyi/platforms/MLU_590/flux_paper_cutout_style/run.sh \
  --prompt 'a layered paper cutout of a lighthouse on an island' --seed 42 --output /outputs/flux_paper_cutout_style/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.85000**, with 76/80 and 15/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model flux_paper_cutout_style
```

Images, detector results and `geneval_metrics.json` go to `outputs/flux_paper_cutout_style/geneval100-mlu590/`.
