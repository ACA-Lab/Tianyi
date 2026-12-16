# Kandinsky 3 on MLU590

Kandinsky 3 generates images from text with a T5 encoder, a UNet and a MoVQ
decoder. All three run in FP16 on MLU590. At 512 × 512, the decoder sends seven
GroupNorm operations to the CPU and returns their results to the card.

## Inference

Run from the repository root. The first run downloads the
[FP16 checkpoint](https://huggingface.co/kandinsky-community/kandinsky-3/tree/bf79e6c219da8a94abb50235fdc4567eb8fb4632).
The [shared configuration](../../../models/kandinsky_3/config.json) uses 50 DDPM
steps at 512 × 512, guidance 7.5, an empty negative prompt and a CPU generator.

```bash
bash tianyi/platforms/MLU_590/kandinsky_3/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/kandinsky_3/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model kandinsky_3
```

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts with seeds
42–141. The CPU evaluator counted 80/80 single-object and 10/20 two-object prompts
as correct. Mean accuracy was **0.75000** on MLU590 and **0.74375** on A100.
