# Ton618 Epic Realism LoRA on MLU590

This FLUX.1-dev LoRA is trained for realistic photographs and dramatic lighting. The MLU recipe applies the adapter to FLUX.1-dev in FP16. It generates 1024 × 1024 images with 28 steps, guidance 3.5 and CPU-seeded noise. [FLUX.1-dev base](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev/summary) · [LoRA](https://huggingface.co/prithivMLmods/Ton618-Epic-Realism-Flux-LoRA/blob/1c5cf898d8d1b1b76c58e80fa38f5947e79838a3/Epic-Realism-Unpruned.safetensors)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the base model and adapter from the linked repositories. With the default output mount, this command writes `outputs/prithiv_flux_ton618_epic_realism/sample.png`.

```sh
bash tianyi/platforms/MLU_590/prithiv_flux_ton618_epic_realism/run.sh \
  --prompt 'a photograph of a hiker beside a glacier at sunrise' --seed 42 --output /outputs/prithiv_flux_ton618_epic_realism/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.83750**, with 78/80 and 14/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model prithiv_flux_ton618_epic_realism
```

Images, detector results and `geneval_metrics.json` go to `outputs/prithiv_flux_ton618_epic_realism/geneval100-mlu590/`.
