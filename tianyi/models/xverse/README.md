# XVerse

Generate 768 × 768 images on one A100 with the [XVerse adapter and LoRA](https://huggingface.co/ByteDance/XVerse/tree/50c5a98e589e1f02e51dc2610b9e3060fe4f0ebb). The runner downloads the pinned FLUX.1-dev and CLIP components, then uses the author's BF16 pipeline with 28 steps and CPU module offload.

```bash
bash tianyi/models/xverse/run.sh \
    --prompt "a photo of a bench" --seed 42 --output outputs/xverse/bench.png
```

The archived [GenEval100](../../../evaluation/geneval/README.md) score is **0.86875**. The run passes the original text prompts unchanged with subject modulation disabled. The score measures text-to-image generation under that setting.

```bash
python3 evaluation/geneval/evaluate.py --model xverse
```
