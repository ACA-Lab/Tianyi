# OOO Anima on MLU590

OOO Anima v10 is a text-to-image checkpoint for anime-style illustrations. It uses the native ComfyUI Anima pipeline, Qwen3-0.6B text encoder and Qwen Image VAE. The default is 1024 × 1024 with 40 Euler ancestral steps, the simple scheduler and guidance 4.5. [Checkpoint](https://huggingface.co/oron1208/OOO_Anima/tree/ec1ffbef9ebecc32dcad56ee3fa4c2214e215bfc) · [Settings](../../../models/ooo_anima/config.json)

```bash
bash tianyi/platforms/MLU_590/ooo_anima/run.sh --prompt 'A watercolor illustration of a cat by a window' --seed 42 --output /outputs/ooo_anima/cat.png
```

The 100-prompt GenEval run scored **0.80000** on MLU590 and **0.76250** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model ooo_anima
```
