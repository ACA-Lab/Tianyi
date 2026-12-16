# TrinArt Characters 19.2M on MLU590

TrinArt Characters is a text-to-image checkpoint for anime character illustrations.
The UNet, text encoder and VAE run in FP16.
GroupNorm rounds the mean and reciprocal standard deviation to FP16 before applying the scale and bias in FP32.

## Inference

Run from the repository root. The first run downloads the
[checkpoint](https://huggingface.co/naclbit/trinart_characters_19.2m_stable_diffusion_v1/tree/8c75dc1b13814f23c5b42faee86dcd880767d26b) from Hugging Face.
The [A100 configuration](../../../models/trinart_characters/config.json) sets
512 × 512 resolution, 50 PNDM steps and guidance 7.5. Both platforms
generate the initial noise on the CPU.

```bash
bash tianyi/platforms/MLU_590/trinart_characters/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/trinart_characters/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model trinart_characters
```

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts with seeds 42–141.
The CPU evaluator averages the accuracies for 80 single-object and 20 two-object prompts.
MLU590 scored **0.6375** and A100 scored **0.63125**.
