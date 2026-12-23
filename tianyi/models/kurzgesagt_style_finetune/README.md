# Kurzgesagt Style Finetune

This Stable Diffusion fine-tune generates flat illustrations in the style of Kurzgesagt.

## Inference

The launcher downloads the weights from Hugging Face on first use.

```sh
bash tianyi/models/kurzgesagt_style_finetune/run.sh --prompt 'a telescope pointed at Saturn' --seed 42 --output /outputs/kurzgesagt_style_finetune/telescope.png
```

The launcher loads the Diffusers components in FP16, including the bundled VAE. It uses 50 steps, guidance scale 7.5, PNDMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/questcoast/SD-Kurzgesagt-style-finetune/tree/e9894369a511e3c1713ab9f5661058702e421278) · [Inference settings](config.json)

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses all 553 prompts with seeds 42–594. The score is the mean accuracy across the six categories.

```sh
python3 evaluation/geneval/evaluate.py --model kurzgesagt_style_finetune --full
```
