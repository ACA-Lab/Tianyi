# HiDream O1 Image FP8 on MLU590

This text-to-image model loads the FP8 checkpoint and casts its weights to BF16 in memory. It uses the original masked SDPA path and generates 2048 × 2048 images with 50 FlowUniPC steps, guidance 5, and shift 3. The sampler uses the request seed plus one for CPU noise. [ModelScope](https://modelscope.cn/models/drbaph/HiDream-O1-Image-FP8/files?Revision=6a5276e70f621a37e88d8d1a73cf028d2f3afbc4) · [Configuration](../../../models/hidream_o1_fp8/config.json)

```sh
bash tianyi/platforms/MLU_590/hidream_o1_fp8/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/hidream_o1_fp8/bench.png
```

The 100-prompt GenEval run scored **0.975** on MLU590 and **0.96875** on A100.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model hidream_o1_fp8
```
