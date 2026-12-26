# seawolf2357 FLUX LoRA on MLU590

This text-to-image pipeline loads the seawolf2357 LoRA on FLUX.1-dev in BF16.
Diffusers moves each component to the MLU as needed and keeps the other weights
in host memory. Sampling uses the native MLU generator.

## Inference

Run from the repository root. The first run downloads
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the [LoRA](https://huggingface.co/seawolf2357/nsfw-detection/tree/968a2a3a0b085e622e1f40c786553bb42acc4c0f)
from Hugging Face. The [A100 configuration](../../../models/seawolf2357_flux_lora/config.json)
uses 20 Euler steps at 512 × 512, guidance 3.5 and a 256-token limit.

```bash
bash tianyi/platforms/MLU_590/seawolf2357_flux_lora/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/seawolf2357_flux_lora/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model seawolf2357_flux_lora
```

[GenEval](../../../../evaluation/geneval/README.md) runs the original prompts with seeds 42–141.
On MLU590 the CPU scorer accepted 79/80 single-object and 16/20 two-object
images. Mean accuracy was **0.89375** on MLU590 and **0.93750** on A100.
