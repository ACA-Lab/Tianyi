# Diffusion-DPO SD 1.5 (M001263)

The [pinned checkpoint](../../../models/dpo_sd15_text2image_v1/config.json) uses FP16, 512 × 512, 50 PNDM steps and guidance 7.5.

```bash
bash tianyi/platforms/MLU_590/dpo_sd15_text2image_v1/run.sh --prompt 'a photo of a bench' --output /outputs/dpo_sd15_text2image_v1.png
python3 evaluation/geneval/evaluate_MLU590.py --model dpo_sd15_text2image_v1
```

Archived MLU590 GenEval100 score **0.68750**.
