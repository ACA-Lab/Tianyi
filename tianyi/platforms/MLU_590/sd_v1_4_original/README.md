# Stable Diffusion v1.4 Original on MLU590

This text-to-image model loads the CLIP encoder, U-Net and VAE from
CompVis's original `sd-v1-4.ckpt`. It runs in FP16 on one MLU590.
The [shared configuration](../../../models/sd_v1_4_original/config.json)
uses 512 × 512, 50 PLMS steps and guidance 7.5. The initial noise uses
a CPU approximation of CUDA Philox.

## Inference

Run from the repository root. The first run downloads the
[checkpoint](https://huggingface.co/CompVis/stable-diffusion-v-1-4-original/tree/f0bb45b49990512c454cf2c5670b0952ef2f9c71)
and [pipeline configuration](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14)
from Hugging Face.

```bash
bash tianyi/platforms/MLU_590/sd_v1_4_original/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/sd_v1_4_original/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model sd_v1_4_original
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
with seeds 42–141. The CPU scorer counted 80/80 single-object and 7/20
two-object matches on MLU590. Mean accuracy was **0.675** on MLU590
and **0.650** on A100.
