# PixArt Sigma with SDXL VAE and T5 (M001546)

The [pinned pipeline](../../../models/pixart_sigma_sdxlvae_t5/config.json) runs at 512 × 512 with 50 DPM-Solver++ steps, guidance 7.5 and an FP32 VAE.

```bash
bash tianyi/platforms/MLU_590/pixart_sigma_sdxlvae_t5/run.sh --prompt 'a photo of a bench' --output /outputs/pixart_sigma_sdxlvae_t5.png
python3 evaluation/geneval/evaluate_MLU590.py --model pixart_sigma_sdxlvae_t5
```

Archived MLU590 GenEval100 score **0.76875**.
