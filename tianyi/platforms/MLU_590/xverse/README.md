# XVerse on MLU590

XVerse adds a modulation adapter and LoRA to FLUX.1-dev. This entry runs the
text-to-image preset used in the A100 GenEval run, with subject modulation
disabled. It downloads the pinned FLUX.1-dev, CLIP and XVerse weights.
[XVerse weights](https://huggingface.co/ByteDance/XVerse/tree/50c5a98e589e1f02e51dc2610b9e3060fe4f0ebb)

Inference runs on one MLU590 in BF16 with 28 steps at 768 × 768. CPU offload
keeps inactive modules in host memory.

```bash
bash tianyi/platforms/MLU_590/xverse/run.sh \
    --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

GenEval generates 100 images on MLU590 and uses the archived CPU scoring path
in the same image.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model xverse
```
