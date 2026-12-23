# FLUX Only Sticker LoRA

This LoRA generates sticker artwork with FLUX.1-dev. The runner adds the
author's `Only Sticker, ` prefix. It uses BF16, 1024 × 1024 images, 28
FlowMatch Euler steps, and guidance 3.5.
[Model card](https://huggingface.co/prithivMLmods/Ton618-Only-Stickers-Flux-LoRA/tree/e807d7f5734cfbdd019f659b8e2a86e1af7fd81c)

## Inference

The first run downloads FLUX.1-dev from ModelScope and the adapter from Hugging Face.

```bash
bash tianyi/models/prithiv_flux_ton618_stickers/run.sh \
    --prompt 'a small orange cat holding a pencil' --seed 42 --output /outputs/sticker.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses 100 prompts with CPU seeds 42–141. Each prompt gets the same prefix as in the single-image example.

```bash
python3 evaluation/geneval/evaluate.py --model prithiv_flux_ton618_stickers
```
