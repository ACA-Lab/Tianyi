# Kurzgesagt Style Fine-tune on MLU590

This Stable Diffusion fine-tune produces flat-color science illustrations. The runner loads the published Diffusers components in FP16. It generates 512 × 512 images with 50 PNDM steps, guidance 7.5 and CPU-seeded noise. [Weights](https://huggingface.co/questcoast/SD-Kurzgesagt-style-finetune/tree/e9894369a511e3c1713ab9f5661058702e421278)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the weights from Hugging Face. With the default output mount, this command writes `outputs/kurzgesagt_style_finetune/sample.png`.

```sh
bash tianyi/platforms/MLU_590/kurzgesagt_style_finetune/run.sh \
  --prompt 'a flat illustration of a telescope pointed at Saturn' --seed 42 --output /outputs/kurzgesagt_style_finetune/sample.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses all 553 prompts with seeds 42–594. The score is the mean accuracy across the six categories.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model kurzgesagt_style_finetune --full
```
