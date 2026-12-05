# DeciDiffusion v1.0 (M000474)

The [pinned pipeline](../../../models/deci_diffusion_v1/config.json) uses the published FlexibleUNet and an FP32 VAE. The archived run used 512 × 512, 50 DDIM steps and guidance 7.5.

```bash
bash tianyi/platforms/MLU_590/deci_diffusion_v1/run.sh --prompt 'a photo of a bench' --output /outputs/deci_v1.png
python3 evaluation/geneval/evaluate_MLU590.py --model deci_diffusion_v1
```

Archived MLU590 GenEval100 score **0.65000**.
