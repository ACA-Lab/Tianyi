# FLUX.1 Schnell on MLU590

FLUX.1 Schnell generates 1024 × 1024 images from text in four denoising steps. The MLU590 entry uses the same single-file transformer and sampling settings as A100, with BF16 inference, a CPU-seeded generator and model CPU offload.

The launcher downloads and verifies the pinned weights on first use. [Checkpoint files and sampling settings](../../../models/flux_1_schnell/config.json) · [ModelScope](https://modelscope.cn/models/black-forest-labs/FLUX.1-schnell)

```sh
bash tianyi/platforms/MLU_590/flux_1_schnell/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_1_schnell/bench.png
```

The 100-prompt GenEval run scored **0.89375** on MLU590 and **0.90000** on A100.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model flux_1_schnell
```
