# Manojb Stable Diffusion 2.1 Base (M001236)

The [pinned Diffusers pipeline](config.json) uses FP16, 512 × 512, 50 PNDM steps and guidance 7.5.

```bash
bash tianyi/platforms/MLU_590/manojb_sd21_base/run.sh --prompt 'a photo of a bench' --output /outputs/manojb.png
python3 evaluation/geneval/evaluate_MLU590.py --model manojb_sd21_base
```

Archived MLU590 GenEval100 score **0.71875**.
