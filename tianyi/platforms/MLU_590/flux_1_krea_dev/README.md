# FLUX.1 Krea Dev on MLU590

FLUX.1 Krea Dev generates images from text. The MLU590 entry uses the same BF16 checkpoint and sampling settings as A100, with 28 denoising steps and guidance 4.5 at 1024 × 1024. A CPU-seeded generator supplies the initial noise, and model CPU offload limits device memory use.

The launcher downloads and verifies the pinned ModelScope weights on first use. [Checkpoint files and sampling settings](../../../models/flux_1_krea_dev/config.json) · [ModelScope](https://modelscope.cn/models/black-forest-labs/FLUX.1-Krea-dev)

```sh
bash tianyi/platforms/MLU_590/flux_1_krea_dev/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_1_krea_dev/bench.png
```

The 100-prompt GenEval run scored **0.94375** on MLU590 and **0.91875** on A100.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model flux_1_krea_dev
```
