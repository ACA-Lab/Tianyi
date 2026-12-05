# Sygil Diffusion (M001998)

The [pinned pipeline](../../../models/sygil_diffusion/config.json) uses FP16 with an FP32 VAE, 512 × 512, 50 Euler steps and guidance 7.5.

```bash
bash tianyi/platforms/MLU_590/sygil_diffusion/run.sh --prompt 'a photo of a bench' --output /outputs/sygil_diffusion.png
python3 evaluation/geneval/evaluate_MLU590.py --model sygil_diffusion
```

Archived MLU590 GenEval100 score **0.62500**.
