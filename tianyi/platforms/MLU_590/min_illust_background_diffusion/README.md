# Min Illust Background Diffusion on MLU590

Min Illust turns a text prompt into an illustrated background. The text encoder
and UNet run in FP16. GroupNorm in the UNet computes in FP32 and returns FP16
activations. The VAE decodes in FP32.

## Inference

Run from the repository root. Both platforms load
[`sjh_style_v1_iter2250.safetensors`](https://huggingface.co/ProGamerGov/Min-Illust-Background-Diffusion/tree/b7cb02a707efcbe2a6d95c590fa484c900661ecd)
from Hugging Face. The [A100 settings](../../../models/min_illust_background_diffusion/config.json)
use 50 PNDM steps at 512 × 512, guidance 7.5 and a CPU generator.

```bash
bash tianyi/platforms/MLU_590/min_illust_background_diffusion/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/min_illust_background_diffusion/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model min_illust_background_diffusion
```

[GenEval](../../../../evaluation/geneval/README.md) generates 100 images with seeds
42–141. The CPU evaluator counted 75/80 single-object and 6/20 two-object matches
for MLU590. Mean accuracy was **0.61875** on MLU590 and **0.60000** on A100.
