# Borderlands Diffusion on MLU590

This Stable Diffusion fine-tune produces bold outlines and cel-shaded illustrations. The runner loads the published Diffusers components in FP16. It generates 512 × 512 images with 50 PNDM steps, guidance 7.5 and CPU-seeded noise. [Weights](https://huggingface.co/PublicPrompts/borderlands/tree/81b50a70533828275796bda7715cc09200f3fbab)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the weights from Hugging Face. With the default output mount, this command writes `outputs/borderlands/sample.png`.

```sh
bash tianyi/platforms/MLU_590/borderlands/run.sh \
  --prompt 'a cel-shaded scene of a truck parked beside a desert diner' --seed 42 --output /outputs/borderlands/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.65000**, with 76/80 and 7/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model borderlands
```

Images, detector results and `geneval_metrics.json` go to `outputs/borderlands/geneval100-mlu590/`.
