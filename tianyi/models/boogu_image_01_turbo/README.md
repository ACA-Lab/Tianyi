# Boogu Image 0.1 Turbo

The archived A100 run used the Turbo pipeline with its own BF16 transformer and Qwen3-VL model, model CPU offload and a CUDA generator. It generated 1024 × 1024 images in four DMD steps with conditioning sigma 0.001, text and image guidance 1 and an empty negative instruction. [Model release](https://huggingface.co/Boogu/Boogu-Image-0.1-Turbo/tree/53ad54522023f64d049f7f38e4d679359ef3fb92) · [Boogu implementation](https://github.com/boogu-project/Boogu-Image/tree/25f8f888298224a94e5ec2abafb98abea9031a0d) · [Generation settings](config.json)

```bash
bash tianyi/models/boogu_image_01_turbo/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/boogu_image_01_turbo/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **1**, with 80 of 80 single-object prompts and 20 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model boogu_image_01_turbo
```
