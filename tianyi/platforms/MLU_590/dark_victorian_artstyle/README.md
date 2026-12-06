# Dark Victorian Artstyle on MLU590

This Stable Diffusion fine-tune produces illustrations with a dark Victorian aesthetic. The runner loads the published Diffusers components in FP16. It generates 512 × 512 images with 50 PNDM steps, guidance 7.5 and CPU-seeded noise. [Weights](https://huggingface.co/proxima/darkvictorian_artstyle/tree/fd76bfd89bf0d063915f7d12548376139570bff2)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the weights from Hugging Face. With the default output mount, this command writes `outputs/dark_victorian_artstyle/sample.png`.

```sh
bash tianyi/platforms/MLU_590/dark_victorian_artstyle/run.sh \
  --prompt 'a Victorian conservatory at night lit by a gas lamp' --seed 42 --output /outputs/dark_victorian_artstyle/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.63750**, with 74/80 and 7/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model dark_victorian_artstyle
```

Images, detector results and `geneval_metrics.json` go to `outputs/dark_victorian_artstyle/geneval100-mlu590/`.
