# DeciDiffusion v1.0 on MLU590

[DeciDiffusion v1.0](https://huggingface.co/Deci/DeciDiffusion-v1-0/tree/99d0c312e8e00e1bfb1aa89ad52b2a34f5829c2d) is a text-to-image model with Deci’s Flexible U-Net. Weights come from Hugging Face on first use.

## Inference

Run from the repository root. The U-Net and text encoder run in FP16. The VAE decodes in FP32.

```bash
bash tianyi/platforms/MLU_590/deci_diffusion_v1/run.sh \
    --prompt 'a bowl of lemons on a kitchen table' --seed 42 --output /outputs/deci_diffusion_v1/sample.png
```

## GenEval

The [settings](../../../models/deci_diffusion_v1/config.json) match the A100 benchmark at 512 × 512 with 50 DDIM steps, guidance 7.5 and seeds 42–141. The benchmark sets guidance rescale to 0.7 and uses the DDIM scheduler with trailing timestep spacing.

GenEval generates one image per prompt on MLU590 and scores all 100 images on CPU in the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.65000** on MLU590 and **0.65000** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model deci_diffusion_v1
```
