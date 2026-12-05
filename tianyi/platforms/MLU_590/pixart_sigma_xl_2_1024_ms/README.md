# PixArt Sigma XL/2 1024 MS (M001544)

The [pinned pipeline](../../../models/pixart_sigma_xl_2_1024_ms/config.json) runs at 512 × 512 with 50 DPM-Solver++ steps, guidance 7.5 and an FP32 VAE.

```bash
bash tianyi/platforms/MLU_590/pixart_sigma_xl_2_1024_ms/run.sh --prompt 'a photo of a bench' --output /outputs/pixart_sigma_xl_2_1024_ms.png
python3 evaluation/geneval/evaluate_MLU590.py --model pixart_sigma_xl_2_1024_ms
```

Archived MLU590 GenEval100 score **0.79375**.
