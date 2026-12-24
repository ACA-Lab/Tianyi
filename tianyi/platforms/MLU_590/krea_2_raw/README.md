# Krea 2 Raw on MLU590

[Krea 2 Raw](https://huggingface.co/krea/Krea-2-Raw/tree/6b0ece7fffb640c5e3bcbe0a7f10f66b8e60a603) is the non-distilled Krea 2 text-to-image model. Accept the model terms and set `HF_TOKEN` to download the checkpoint.

## Inference

Generate a 1024 × 1024 image with 52 FlowMatch Euler steps, guidance 3.5 and an empty negative prompt. The text encoder, transformer and VAE run in BF16 on one MLU590. Idle components stay in host memory.

```bash
bash tianyi/platforms/MLU_590/krea_2_raw/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/krea_2_raw/bench.png
```

## GenEval

The evaluator uses the same settings for the first 100 prompts with CPU seeds 42–141. The detector and CLIP run on CPU.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model krea_2_raw
```
