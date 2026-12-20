# Openjourney v4 on MLU590

[Openjourney v4](https://huggingface.co/prompthero/openjourney-v4/tree/b195ed2d503f3eb29637050a886d77bd81d35f0e) is a Stable Diffusion checkpoint from PromptHero for text-to-image generation. Weights come from Hugging Face on first use.

## Inference

Run from the repository root. The text encoder and U-Net run in FP16. The VAE decodes in FP32.

```bash
bash tianyi/platforms/MLU_590/openjourney_v4/run.sh \
    --prompt 'a castle in the clouds at dawn' --seed 42 --output /outputs/openjourney_v4/sample.png
```

## GenEval

The [settings](../../../models/openjourney_v4/config.json) match the A100 benchmark at 512 × 512 with 50 PNDM steps, guidance 7.5 and seeds 42–141. The evaluator passes each prompt to the model unchanged.

GenEval generates one image per prompt on MLU590 and scores all 100 images on CPU in the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.73125** on MLU590 and **0.70625** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model openjourney_v4
```
