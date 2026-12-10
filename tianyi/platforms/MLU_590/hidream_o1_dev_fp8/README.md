# HiDream O1 Image Dev FP8 on MLU590

This text-to-image model loads the author's FP8 checkpoint and casts its weights to BF16 in memory. Sampling uses the original masked SDPA path and 28 steps at guidance 0. The output is generated at 2048 × 2048 and resized to 1024 × 1024 with Lanczos. [ModelScope](https://modelscope.cn/models/drbaph/HiDream-O1-Image-Dev-FP8/files?Revision=6cfc7861f1e3cfbf22e1eb2f2619005fe9bac0a7) · [Configuration](../../../models/hidream_o1_dev_fp8/config.json)

```sh
bash tianyi/platforms/MLU_590/hidream_o1_dev_fp8/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/hidream_o1_dev_fp8/bench.png
```

The 100-prompt GenEval run scored **1.000** on MLU590 and **0.975** on A100.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model hidream_o1_dev_fp8
```
