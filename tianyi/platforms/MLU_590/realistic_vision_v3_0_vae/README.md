# Realistic Vision V3.0 VAE on MLU590

Realistic Vision V3.0 is a Stable Diffusion fine-tune for photorealistic images.
This release includes its own VAE. The first run downloads the
[FP16 pipeline components](https://huggingface.co/SG161222/Realistic_Vision_V3.0_VAE/tree/74923bd9d4ca21350afe558823115decd9803685)
from Hugging Face.

## Inference

Run from the repository root. The [A100 configuration](../../../models/realistic_vision_v3_0_vae/config.json)
sets the negative prompt, 512 × 512 resolution, 30 Euler Ancestral steps and guidance 5.0.
MLU590 uses a Philox approximation for the initial noise and each scheduler step.

```bash
bash tianyi/platforms/MLU_590/realistic_vision_v3_0_vae/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/realistic_vision_v3_0_vae/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model realistic_vision_v3_0_vae
```

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts with seeds 42–141.
The CPU evaluator counted 78/80 single-object and 10/20 two-object matches for
MLU590. Mean accuracy was **0.7375** on MLU590 and **0.74375** on A100.
