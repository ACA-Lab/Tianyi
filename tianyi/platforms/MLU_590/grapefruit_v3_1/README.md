# Grapefruit V3.1 on MLU590

Grapefruit V3.1 is a Stable Diffusion checkpoint for anime-style illustrations.
The text encoder and UNet run in FP16. The pipeline converts the latents to
FP32 before decoding them with the FP32 VAE.

## Inference

Run from the repository root. The first run downloads
[`grapefruitV3.1.safetensors`](https://huggingface.co/iZELX1/Grapefruit/tree/68aae4d5a6261841685a9a2e52d0874d3b2aedd4)
from Hugging Face and the SD 1.5 configuration from ModelScope.
The [A100 configuration](../../../models/grapefruit_v3_1/config.json) sets
512 × 512 resolution, 50 DDIM steps, guidance 7.5 and a CPU generator.

```bash
bash tianyi/platforms/MLU_590/grapefruit_v3_1/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/grapefruit_v3_1/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model grapefruit_v3_1
```

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts and seeds 42–141.
The CPU evaluator counted 75/80 single-object and 11/20 two-object matches on
MLU590. Mean accuracy was **0.74375** on MLU590 and **0.725** on A100.
