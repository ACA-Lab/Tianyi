# HiDream O1 Image Dev 2604 on MLU590

The 2604 release of HiDream O1 Image Dev uses a BF16 Pixel-DiT for text-to-image generation. It uses the same 28-step sampler as Dev with guidance 0. The output is generated at 2048 × 2048 and resized to 512 × 512 with Lanczos. The launcher downloads the pinned 2604 checkpoint on first use. [ModelScope](https://modelscope.cn/models/HiDream-ai/HiDream-O1-Image-Dev-2604/files?Revision=9c8580d09f0bacc2f7848732393a991157b7ebd3) · [Configuration](../../../models/hidream_o1_dev_2604/config.json)

```sh
bash tianyi/platforms/MLU_590/hidream_o1_dev_2604/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/hidream_o1_dev_2604/bench.png
```

The 100-prompt GenEval run scored **0.950** on MLU590 and **0.975** on A100.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model hidream_o1_dev_2604
```
