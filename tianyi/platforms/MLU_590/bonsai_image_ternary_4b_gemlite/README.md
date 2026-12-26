# Bonsai Image Ternary 4B on MLU590

PrismML's text-to-image model uses a 2-bit ternary GemLite transformer, a 4-bit HQQ text encoder and a BF16 VAE. The MLU adapter unpacks the published weights at load time and runs the FP16 linear layers with FP32 accumulation. Both platforms use four FlowMatch Euler steps, guidance 1, and CPU-seeded noise for 1024 × 1024 images. [Checkpoint and settings](../../../models/bonsai_image_ternary_4b_gemlite/config.json)

```bash
bash tianyi/platforms/MLU_590/bonsai_image_ternary_4b_gemlite/run.sh \
    --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

The shared MLU590 image downloads the pinned files from Hugging Face. The 100-prompt GenEval archive scored **0.86875** on MLU590 and **0.84375** on A100. [GenEval protocol](../../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model bonsai_image_ternary_4b_gemlite
```
