# FLUX Only Sticker LoRA on MLU590

This FLUX.1-dev LoRA generates sticker artwork. The runner adds the author's
`Only Sticker, ` prefix and shares the A100 sampling configuration. It uses
BF16, 1024 × 1024 images, 28 FlowMatch Euler steps, and guidance 3.5.
[Model card](https://huggingface.co/prithivMLmods/Ton618-Only-Stickers-Flux-LoRA/tree/e807d7f5734cfbdd019f659b8e2a86e1af7fd81c)

```bash
bash tianyi/platforms/MLU_590/prithiv_flux_ton618_stickers/run.sh \
    --prompt 'a small orange cat holding a pencil' --seed 42 --output /outputs/sticker.png
```

GenEval uses the first 100 prompts and CPU seeds 42–141.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model prithiv_flux_ton618_stickers
```
