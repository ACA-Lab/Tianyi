# Plat Diffusion on MLU590

Plat Diffusion is a Stable Diffusion fine-tune for anime illustrations. The runner loads the published Diffusers components in FP16. It generates 512 × 512 images with 50 DDIM steps, guidance 7.5 and CPU-seeded noise. [Weights](https://huggingface.co/p1atdev/plat-diffusion/tree/ad36c1566e3f540fba01738d9f0113bdbe8c91e2)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the weights from Hugging Face. With the default output mount, this command writes `outputs/plat_diffusion/sample.png`.

```sh
bash tianyi/platforms/MLU_590/plat_diffusion/run.sh \
  --prompt 'an anime illustration of a greenhouse at dusk' --seed 42 --output /outputs/plat_diffusion/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.25625**, with 37/80 and 1/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model plat_diffusion
```

Images, detector results and `geneval_metrics.json` go to `outputs/plat_diffusion/geneval100-mlu590/`.
