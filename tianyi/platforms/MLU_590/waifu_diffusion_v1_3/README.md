# Waifu Diffusion v1.3 (M000792)

The [pinned checkpoint](../../../models/waifu_diffusion_v1_3/config.json) uses FP16, 512 × 512, 20 PNDM steps and guidance 7.5.

```bash
bash tianyi/platforms/MLU_590/waifu_diffusion_v1_3/run.sh --prompt 'a photo of a bench' --output /outputs/waifu_diffusion_v1_3.png
python3 evaluation/geneval/evaluate_MLU590.py --model waifu_diffusion_v1_3
```

Archived MLU590 GenEval100 score **0.62500**.
