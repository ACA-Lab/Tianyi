# NeverEnding Dream 1.22 on MLU590

[NeverEnding Dream 1.22](https://huggingface.co/Lykon/NeverEnding-Dream) is a Stable Diffusion 1.5 checkpoint with a built-in VAE. The MLU590 runner shares the [checkpoint and sampling settings](../../../models/never_ending_dream_1_22/config.json) with A100. It generates 512 × 768 images with 20 DPM++ SDE Karras steps and guidance 9.0. Both runners use the penultimate CLIP layer (`clip_skip=1` in Diffusers) and sample the initial and SDE noise on CPU.

## Inference

Run from the repository root. The first launch downloads the checkpoint and SD 1.5 configuration from Hugging Face. The text encoder, UNet and VAE run in FP16 on MLU590.

```bash
bash tianyi/platforms/MLU_590/never_ending_dream_1_22/run.sh \
    --prompt 'a mountain village in early spring' --seed 42 \
    --output /outputs/never_ending_dream_1_22/sample.png
```

## GenEval

The [evaluator](../../../../evaluation/geneval/README.md) generates 100 images on MLU590 with seeds 42–141 and scores them on CPU. The mean of the single-object and two-object accuracy rates was **0.81875** on MLU590 and **0.82500** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model never_ending_dream_1_22
```
