# Kawaiinimal Icons on MLU590

Kawaiinimal Icons generates minimalist icons with rounded shapes and soft colors. The runner loads the published Diffusers components in FP16. It generates 512 × 512 images with 50 PNDM steps, guidance 7.5 and CPU-seeded noise. [Weights](https://huggingface.co/proxima/kawaiinimal-icons/tree/ac989f328ec9fae5305dbdc77ec84773cc4e2140)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the weights from Hugging Face. With the default output mount, this command writes `outputs/kawaiinimal_icons/sample.png`.

```sh
bash tianyi/platforms/MLU_590/kawaiinimal_icons/run.sh \
  --prompt 'a minimalist icon of a small blue whale' --seed 42 --output /outputs/kawaiinimal_icons/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.63750**, with 78/80 and 6/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model kawaiinimal_icons
```

Images, detector results and `geneval_metrics.json` go to `outputs/kawaiinimal_icons/geneval100-mlu590/`.
