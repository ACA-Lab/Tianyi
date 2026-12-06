# Fantassified Icons on MLU590

Fantassified Icons generates illustrated inventory icons from text. The runner loads the published Diffusers components in FP16. It generates 512 × 512 images with 50 DDIM steps, guidance 7.5 and CPU-seeded noise. [Weights](https://huggingface.co/proxima/fantassified_icons/tree/84610a6a550ba13e350767c162b4cdfd26872124)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the weights from Hugging Face. With the default output mount, this command writes `outputs/fantassified_icons/sample.png`.

```sh
bash tianyi/platforms/MLU_590/fantassified_icons/run.sh \
  --prompt 'a fantasy inventory icon of a silver compass' --seed 42 --output /outputs/fantassified_icons/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.60000**, with 80/80 and 4/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model fantassified_icons
```

Images, detector results and `geneval_metrics.json` go to `outputs/fantassified_icons/geneval100-mlu590/`.
