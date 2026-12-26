# HiDream O1 Image Dev on MLU590

HiDream O1 Image Dev is a text-to-image model with a BF16 Pixel-DiT. It runs the author's 28-step sampler at guidance 0 and generates at 2048 × 2048 before resizing to 512 × 512 with Lanczos. The first run downloads the pinned A100 checkpoint. [ModelScope](https://modelscope.cn/models/HiDream-ai/HiDream-O1-Image-Dev/files?Revision=07341e6df30eeb4be9a6c261c3243f2333aa3ada) · [Configuration](../../../models/hidream_o1_dev/config.json)

```sh
bash tianyi/platforms/MLU_590/hidream_o1_dev/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/hidream_o1_dev/bench.png
```

A100 and MLU590 both scored **0.975** on the 100-prompt GenEval run.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model hidream_o1_dev
```
