# Boogu Image 0.1 Base on MLU590

Boogu Image 0.1 Base generates 2048 × 2048 images from text in 50 FlowMatch Euler steps at guidance 4. The BF16 pipeline uses model CPU offload and runs the original complex rotary calculation on the CPU. The first run downloads the pinned checkpoint used by A100. [Checkpoint](https://huggingface.co/Boogu/Boogu-Image-0.1-Base/tree/334ad7e5c6343d33308b306127e047b133e86926) · [Generation settings](../../../models/boogu_image_01_base/config.json)

```bash
bash tianyi/platforms/MLU_590/boogu_image_01_base/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/boogu_image_01_base/bench.png
```

The 100-prompt GenEval run scored **0.950** on MLU590 and **0.975** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model boogu_image_01_base
```
