# FLUX Isometric Skeumorphic 3D on MLU590

This LoRA gives FLUX.1-dev illustrations an isometric, three-dimensional look.
The model runs in BF16 on one MLU590. Diffusers 0.30.3 computes rotary embedding
frequencies in FP64, so the adapter builds them on the CPU and sends the result
back to the MLU.

## Inference

Run from the repository root. The first run downloads
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from
ModelScope and the [LoRA](https://huggingface.co/multimodalart/isometric-skeumorphic-3d-bnb/tree/cfd680f711c022aeaab22abd34fee5554e6976f5)
from Hugging Face. The [A100 configuration](../../../models/flux_isometric_skeumorphic/config.json)
uses 20 Euler steps at 512 × 512, guidance 3.5 and a 256-token limit.
The MLU adapter approximates the initial CUDA noise with Philox.

```bash
bash tianyi/platforms/MLU_590/flux_isometric_skeumorphic/run.sh \
    --prompt 'an isometric view of a miniature bookshop' --seed 42 --output /outputs/flux_isometric_skeumorphic/shop.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model flux_isometric_skeumorphic
```

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts and seeds 42–141.
The CPU scorer counted 79/80 single-object and 17/20 two-object images as
correct on both platforms. The two groups averaged **0.91875**.
