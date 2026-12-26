# Boogu Image 0.1 Turbo on MLU590

Boogu Image 0.1 Turbo is the distilled text-to-image model in the Boogu Image 0.1 family. It generates 1024 × 1024 images in four DMD steps at guidance 1. The BF16 pipeline uses model CPU offload and the same pinned checkpoint and sampling settings as A100. [Checkpoint](https://huggingface.co/Boogu/Boogu-Image-0.1-Turbo/tree/53ad54522023f64d049f7f38e4d679359ef3fb92) · [Generation settings](../../../models/boogu_image_01_turbo/config.json)

```bash
bash tianyi/platforms/MLU_590/boogu_image_01_turbo/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/boogu_image_01_turbo/bench.png
```

Both platforms scored **1.000** on the 100-prompt GenEval run.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model boogu_image_01_turbo
```
