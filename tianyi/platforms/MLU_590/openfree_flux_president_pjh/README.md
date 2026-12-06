# FLUX President PJH LoRA on MLU590

This FLUX.1-dev LoRA is a portrait adapter trained on images of Park Chung Hee. The MLU recipe applies the adapter to FLUX.1-dev in FP16. It generates 1024 × 1024 images with 28 steps, guidance 3.5 and CPU-seeded noise. [FLUX.1-dev base](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev/summary) · [LoRA](https://huggingface.co/openfree/president-pjh/blob/6d920653a67f57dd8d3203de4f311a2f5a18e865/president-pjh.safetensors)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the base model and adapter from the linked repositories. With the default output mount, this command writes `outputs/openfree_flux_president_pjh/sample.png`.

```sh
bash tianyi/platforms/MLU_590/openfree_flux_president_pjh/run.sh \
  --prompt 'a studio portrait of Park Chung Hee in a dark suit' --seed 42 --output /outputs/openfree_flux_president_pjh/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.90625**, with 77/80 and 17/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model openfree_flux_president_pjh
```

Images, detector results and `geneval_metrics.json` go to `outputs/openfree_flux_president_pjh/geneval100-mlu590/`.
