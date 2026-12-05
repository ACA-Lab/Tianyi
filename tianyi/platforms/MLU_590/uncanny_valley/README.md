# Uncanny Valley (M000467)

Inference uses 512 × 512 images, 50 DDIM steps, guidance 7.5 and a CPU generator. The MLU run uses OpenAI CLIP ViT-L/14 and FP32 VAE decoding.

```bash
bash tianyi/platforms/MLU_590/uncanny_valley/run.sh --prompt 'a photo of a bench' --output /outputs/uncanny_valley.png
python3 evaluation/geneval/evaluate_MLU590.py --model uncanny_valley
```

The archived MLU590 GenEval100 score was **0.71250**. The evaluation uses the first 100 official prompts and seeds 42–141.
