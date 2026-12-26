# M3LT on MLU590

[M3LT](https://huggingface.co/alvdansen/m3lt/tree/7e663b1cb680501c40a6280e02a996183df38816) is a style LoRA for Stable Diffusion XL. The author uses `style of TOK` in prompts for surreal illustrations.

## Inference

Run from the repository root with the shared MLU590 image and [A100 noise tables](../chronoedit_14b/README.md#inference). The first run downloads SDXL 1.0 and M3LT from Hugging Face. The [A100 configuration](../../../models/sdxl_m3lt/config.json) sets the LoRA scale to 1.0, with 20 Euler steps, guidance 5 and the negative prompt `bad, messy, ugly` at 512 × 512.

```sh
bash tianyi/platforms/MLU_590/sdxl_m3lt/run.sh \
    --prompt 'a creature in the style of TOK' --seed 42 --output /outputs/sdxl_m3lt/creature.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model sdxl_m3lt
```

[GenEval](../../../../evaluation/geneval/README.md) keeps the 100 prompts unchanged and uses seeds 42–141. The LoRA stays loaded without adding the trigger phrase. The CPU detector scored **0.08125** on MLU590, matching A100.
