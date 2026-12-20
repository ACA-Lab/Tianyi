# Juggernaut XL v9 on MLU590

[Juggernaut XL v9](https://huggingface.co/RunDiffusion/Juggernaut-XL-v9/tree/cf419233522daa0b9ea36c3aff98fa2cab1fb0fb) is a text-to-image checkpoint based on SDXL. Weights come from Hugging Face on first use.

## Inference

Run from the repository root. Both text encoders load the position IDs from the published FP16 weights. The VAE decodes in FP32.

```bash
bash tianyi/platforms/MLU_590/juggernaut_xl_v9/run.sh \
    --prompt 'a mountain cabin beside a lake' --seed 42 --output /outputs/juggernaut_xl_v9/sample.png
```

## GenEval

The [settings](../../../models/juggernaut_xl_v9/config.json) match the A100 benchmark at 512 × 512 with 50 DDPM steps, guidance 7.5 and seeds 42–141. The DDPM scheduler uses trailing timestep spacing.

GenEval generates one image per prompt on MLU590 and scores all 100 images on CPU in the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.84375** on MLU590 and **0.85000** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model juggernaut_xl_v9
```
