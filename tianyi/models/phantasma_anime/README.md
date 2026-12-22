# Phantasma Anime

[Phantasma Anime](https://huggingface.co/alvdansen/phantasma-anime/tree/33903adfa2118d48b30c6048242a27cfe1c60168) is an SDXL LoRA for anime illustrations. It uses SDXL Base 1.0 with 50 Euler steps, guidance 7.5 and 512 × 512 output. Both runners use LoRA scale 1.0 and the negative prompt `ugly, messy, bad` from the model card. Both platforms use a CPU generator for the initial noise.

## Inference

```bash
bash tianyi/models/phantasma_anime/run.sh --prompt 'a train crossing a bridge at sunrise' --seed 42 --output /outputs/phantasma_anime/sample.png
```

## GenEval

The [100-prompt evaluation](../../../evaluation/geneval/README.md) scored **0.60000** on A100 with the [settings above](config.json).

```bash
python3 evaluation/geneval/evaluate.py --model phantasma_anime
```
