# DALL-E 3 XL v2 LoRA on MLU590

DALL-E 3 XL v2 is a text-to-image LoRA for SDXL. This example loads it
on Fluently XL v2 at weight 0.8 and keeps the adapter separate from the
FP16 base weights.

## Inference

Run from the repository root. The first run downloads
[Fluently XL v2](https://huggingface.co/fluently/Fluently-XL-v2),
the [SDXL configuration](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0)
and the [LoRA](https://huggingface.co/ehristoforu/dalle-3-xl-v2)
from Hugging Face. The [shared configuration](../../../models/dalle_3_xl_v2/config.json)
pins all three revisions and the negative prompt. Sampling uses 24 Euler
steps, guidance 5 and a 768 × 768 canvas. The MLU adapter uses Philox to
approximate the initial CUDA noise.

```bash
bash tianyi/platforms/MLU_590/dalle_3_xl_v2/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/dalle_3_xl_v2/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model dalle_3_xl_v2
```

[GenEval](../../../../evaluation/geneval/README.md) uses seeds 42–141.
The CPU scorer matched 79/80 single-object and 14/20 two-object prompts
on both platforms, giving a mean accuracy of **0.84375**.
