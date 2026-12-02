# Boogu Image 0.1 Turbo FP8

The A100 run decoded this release's original FP8 weights to BF16 in memory. The transformer used its serialized TorchAO scales. Its source contained 26 tensors with nonfinite values, which the run preserved. The Qwen3-VL model used each weight's saved 128 × 128 block scales. The official Turbo pipeline then generated at 1024 × 1024 in four DMD steps with text guidance 1 and conditioning sigma 0.001. This score describes BF16 execution on A100. [Model release](https://huggingface.co/Boogu/Boogu-Image-0.1-Turbo-fp8/tree/ef4a85f4476b0d2c748cff41ee8da56f09df8ec4) · [Boogu implementation](https://github.com/boogu-project/Boogu-Image/tree/25f8f888298224a94e5ec2abafb98abea9031a0d) · [Generation settings](config.json)

```bash
bash tianyi/models/boogu_image_01_turbo_fp8/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/boogu_image_01_turbo_fp8/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **1**, with 80 of 80 single-object prompts and 20 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model boogu_image_01_turbo_fp8
```
