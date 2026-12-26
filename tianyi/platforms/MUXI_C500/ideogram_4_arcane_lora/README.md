# Ideogram 4 Arcane Style LoRA on MetaX C500

This rank-32 adapter adds an Arcane-inspired style to the positive branch of
Ideogram 4 FP8. Inference uses BF16 computation, the native logit-normal
schedule, 12 steps and guidance 7 at 512 × 512.

Accept the Ideogram model terms and set `HF_TOKEN` so the shared C500 image
can download the base checkpoint. Run from the repository root with an
allocated render node.
[FP8 base](https://huggingface.co/ideogram-ai/ideogram-4-fp8/tree/ee79a7237b519f1402ceacf952f30c8a31ec5073) · [Arcane adapter](https://huggingface.co/DeverStyle/Ideogram-4.0-Loras/tree/54c5d62741ff58faa0a2e6b107c6a71ff272d617)

```sh
tianyi/platforms/MUXI_C500/ideogram_4_arcane_lora/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/ideogram_4_arcane_lora/bench.png
```

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ideogram_4_arcane_lora
```

The evaluator uses the first 100 official GenEval prompts with seeds 42–141.
[Evaluation](../../../../evaluation/geneval/README.md)
