# Food Crit on MLU590

Food Crit is a Stable Diffusion fine-tune for food-themed illustrations. The runner loads the published Diffusers components in FP16. It generates 512 × 512 images with 50 PNDM steps, guidance 7.5 and CPU-seeded noise. [Weights](https://huggingface.co/plasmo/food-crit/tree/b34f0967e3d296af6184a818b3c70d7aa2b4af50)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the weights from Hugging Face. With the default output mount, this command writes `outputs/food_crit/sample.png`.

```sh
bash tianyi/platforms/MLU_590/food_crit/run.sh \
  --prompt 'a plate of dumplings with a small dish of chili oil' --seed 42 --output /outputs/food_crit/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.57500**, with 76/80 and 4/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model food_crit
```

Images, detector results and `geneval_metrics.json` go to `outputs/food_crit/geneval100-mlu590/`.
