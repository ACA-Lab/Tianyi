# LCM Dreamshaper v7 on MLU590

[LCM Dreamshaper v7](https://huggingface.co/SimianLuo/LCM_Dreamshaper_v7/tree/a85df6a8bd976cdd08b4fd8f3b73f229c9e54df5) is a latent consistency model distilled from DreamShaper v7 for text-to-image generation. The launcher downloads the weights from Hugging Face on first use.

## Inference

Run from the repository root. The pipeline uses FP16 on MLU590 and decodes images in FP32.

```bash
bash tianyi/platforms/MLU_590/lcm_dreamshaper_v7/run.sh \
    --prompt 'a lighthouse at sunrise' --seed 42 --output /outputs/lcm_dreamshaper_v7/sample.png
```

## GenEval

The [settings](../../../models/lcm_dreamshaper_v7/config.json) match the A100 benchmark at 512 × 512 with 50 LCM steps, guidance 7.5 and seeds 42–141. GenEval generates one image per prompt on MLU590 and scores all 100 images on CPU in the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.77500** on MLU590 and **0.78750** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model lcm_dreamshaper_v7
```
