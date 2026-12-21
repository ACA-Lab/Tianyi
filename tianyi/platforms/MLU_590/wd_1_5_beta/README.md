# Waifu Diffusion 1.5 Beta on MLU590

Waifu Diffusion 1.5 Beta generates anime-style images from text. The [shared configuration](../../../models/wd_1_5_beta/config.json) pins the model and the Anime2 VAE to specific revisions.

## Inference

The FP16 pipeline uses 40 PNDM steps, guidance 7 and a fixed negative prompt at 768 × 768.

```bash
bash tianyi/platforms/MLU_590/wd_1_5_beta/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/wd_1_5_beta/sample.png
```

## GenEval

The evaluator uses the first 100 prompts and seeds 42–141. Images are generated on MLU590 and scored on CPU in the same Docker image. The [GenEval](../../../../evaluation/geneval/README.md) score was **0.68750** on MLU590 and **0.71250** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model wd_1_5_beta
```
