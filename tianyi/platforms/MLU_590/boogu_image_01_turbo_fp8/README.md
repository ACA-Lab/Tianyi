# Boogu Image 0.1 Turbo FP8 on MLU590

This entry downloads the original FP8 Turbo weights and converts the transformer and Qwen3-VL weights to BF16 in memory using their saved scales. It uses the same four DMD steps, 1024 × 1024 resolution and guidance 1 as A100. [Checkpoint](https://huggingface.co/Boogu/Boogu-Image-0.1-Turbo-fp8/tree/ef4a85f4476b0d2c748cff41ee8da56f09df8ec4) · [Generation settings](../../../models/boogu_image_01_turbo_fp8/config.json)

```bash
bash tianyi/platforms/MLU_590/boogu_image_01_turbo_fp8/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/boogu_image_01_turbo_fp8/bench.png
```

The 100-prompt GenEval run scored **0.950** on MLU590 and **1.000** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model boogu_image_01_turbo_fp8
```
