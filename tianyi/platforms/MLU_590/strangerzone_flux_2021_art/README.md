# StrangerZone FLUX 2021 Art on MLU590

[2021 Art](https://huggingface.co/strangerzonehf/Flux-Ultimate-LoRA-Collection/tree/e2583267514bab250c754df20dfc6f2f0af3db6e) is an illustration adapter for FLUX. The shared ComfyUI graph loads it into StableDiffusionVN FLUX Dev v1 with model and text-encoder strengths of 1. It generates 512 × 512 images with 20 Euler steps, the simple schedule and CFG 1.

## Inference

Run from the repository root. The runner downloads the pinned checkpoint and adapter.

```bash
tianyi/platforms/MLU_590/strangerzone_flux_2021_art/run.sh \
    --prompt 'A photo of a bench.' --seed 42 --output /outputs/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model strangerzone_flux_2021_art
```

Both platforms scored 0.8125 using the original 100 GenEval prompts. This run measures object adherence with the adapter loaded.
