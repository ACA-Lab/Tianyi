# Kolors on MLU590

[Kolors](https://huggingface.co/Kwai-Kolors/Kolors) uses ChatGLM to encode Chinese and English prompts. The MLU590 launcher keeps the text encoder, UNet and VAE on one card in FP16. It downloads the [same components](../../../models/kolors/config.json) as the A100 launcher.

## Inference

The default settings are 512 × 512, 25 Euler steps, guidance 5 and an empty negative prompt. A CPU generator supplies the initial noise.

```sh
bash tianyi/platforms/MLU_590/kolors/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/kolors/bench.png
```

## GenEval

The 100 prompts use seeds 42–141. Both platforms passed 76 of 80 single-object prompts. MLU590 passed 8 of 20 two-object prompts and A100 passed 7, giving overall scores of **0.675** and **0.65**.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model kolors
```
