# All-In-One Pixel Model on MLU590

All-In-One Pixel Model turns a text prompt into pixel art.
The UNet, text encoder and VAE run in FP16.
GroupNorm rounds the mean and reciprocal standard deviation to FP16 before applying the scale and bias in FP32.

## Inference

Run from the repository root. The first run downloads the
[checkpoint](https://huggingface.co/PublicPrompts/All-In-One-Pixel-Model/tree/b4330356edc9eaeb98571c144e8bbabe8bb15897) from Hugging Face.
The [A100 configuration](../../../models/all_in_one_pixel_model/config.json) sets
512 × 512 resolution, 50 PNDM steps and guidance 7.5. Both platforms
generate the initial noise on the CPU.

```bash
bash tianyi/platforms/MLU_590/all_in_one_pixel_model/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/all_in_one_pixel_model/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model all_in_one_pixel_model
```

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts with seeds 42–141.
The CPU evaluator averages the accuracies for 80 single-object and 20 two-object prompts.
MLU590 scored **0.6375** and A100 scored **0.6125**.
