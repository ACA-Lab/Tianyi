# FLUX Coloring Book LoRA on MLU590

This FLUX.1-dev LoRA draws outlined coloring book illustrations. The MLU recipe applies the adapter to FLUX.1-dev in FP16. It generates 1024 × 1024 images with 28 steps, guidance 3.5 and CPU-seeded noise. [FLUX.1-dev base](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev/summary) · [LoRA](https://huggingface.co/prithivMLmods/Coloring-Book-Flux-LoRA/blob/e2b797d774121d1d8c78873c6668dd5c45194e7c/coloring-book.safetensors)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the base model and adapter from the linked repositories. With the default output mount, this command writes `outputs/prithiv_flux_coloring_book/sample.png`.

```sh
bash tianyi/platforms/MLU_590/prithiv_flux_coloring_book/run.sh \
  --prompt 'a coloring book illustration of an owl in an oak tree' --seed 42 --output /outputs/prithiv_flux_coloring_book/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.91250**, with 78/80 and 17/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model prithiv_flux_coloring_book
```

Images, detector results and `geneval_metrics.json` go to `outputs/prithiv_flux_coloring_book/geneval100-mlu590/`.
