# Phantasma Anime on MLU590

[Phantasma Anime](https://huggingface.co/alvdansen/phantasma-anime) is an SDXL LoRA for anime illustrations. The MLU590 runner shares the [LoRA and sampling settings](../../../models/phantasma_anime/config.json) with A100. It generates 512 × 512 images with 50 Euler steps and guidance 7.5. Both runners use LoRA scale 1.0 and the negative prompt `ugly, messy, bad` from the model card.

## Inference

Run from the repository root. The first run downloads SDXL Base 1.0 and the LoRA from Hugging Face. Both platforms use a CPU generator for the initial noise, run the UNet in FP16 and decode in FP32.

```bash
bash tianyi/platforms/MLU_590/phantasma_anime/run.sh \
    --prompt 'a train crossing a bridge at sunrise' --seed 42 \
    --output /outputs/phantasma_anime/sample.png
```

## GenEval

The [evaluator](../../../../evaluation/geneval/README.md) generates 100 images on MLU590 with seeds 42–141 and scores them on CPU. The mean of the single-object and two-object accuracy rates was **0.61875** on MLU590 and **0.60000** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model phantasma_anime
```
