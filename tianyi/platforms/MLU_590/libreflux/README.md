# LibreFLUX on MLU590

LibreFLUX is a text-to-image model with masked text attention. The launcher
downloads the [publisher’s checkpoint and Python pipeline](https://huggingface.co/jimmycarter/LibreFLUX/tree/af3b87165c5871b7db7ab5d2afd44cc99d5727bf).
It builds the rotary tables in FP64 on the CPU and reuses them on the card.
The text encoders, transformer and VAE run in BF16 on MLU590. Idle components
move to host memory.

## Inference

Run from the repository root. The [shared configuration](../../../models/libreflux/config.json)
uses 28 steps, guidance 3.5 and the negative prompt `blurry`. The pipeline
generates 1024 × 1024 images with a seeded CPU generator.

```bash
bash tianyi/platforms/MLU_590/libreflux/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/libreflux/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model libreflux
```

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts with seeds
42–141. The CPU evaluator counted 75/80 single-object and 13/20 two-object
prompts as correct. Mean accuracy was **0.79375** on MLU590 and **0.77500** on A100.
