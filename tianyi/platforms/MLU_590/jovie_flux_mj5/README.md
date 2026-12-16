# Jovie MJ5 FLUX LoRA on MLU590

MJ5 is a style LoRA for FLUX.1-dev. The text encoders and denoiser run in FP16,
and the VAE decodes in FP32. The MLU590 launcher keeps the standard Transformers
RMSNorm in all 49 T5 normalization layers.

## Inference

Run from the repository root. The first run downloads
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope
and [mj5.safetensors](https://huggingface.co/Jovie/Midjourney/tree/f231dd808a1112434d465bf24c8d05d5523f89d4)
from Hugging Face. The [shared settings](../../../models/jovie_flux_mj5/config.json)
use 50 FlowMatch Euler steps at 512 × 512, guidance 7.5, an empty negative prompt
and a CPU generator.

```bash
bash tianyi/platforms/MLU_590/jovie_flux_mj5/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/jovie_flux_mj5/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model jovie_flux_mj5
```

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts with seeds
42–141. The CPU evaluator counted 79/80 single-object and 13/20 two-object prompts
as correct on each platform. Mean accuracy was **0.81875** on both.
