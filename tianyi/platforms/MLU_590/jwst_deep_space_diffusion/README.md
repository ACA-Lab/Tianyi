# JWST Deep Space Diffusion on MLU590

[JWST Deep Space Diffusion](https://huggingface.co/dallinmackay/JWST-Deep-Space-diffusion/tree/774475adc0d65536f83d3e268371f02e2880c431) generates deep-space scenes from text. The launcher uses the Diffusers release on Hugging Face, including its PNDM scheduler.

## Inference

One MLU590 generates a 512 × 512 image in FP16. The [A100 and MLU settings](../../../models/jwst_deep_space_diffusion/config.json) use PNDM with 50 steps, guidance 7.5 and a seeded CPU generator.

```bash
bash tianyi/platforms/MLU_590/jwst_deep_space_diffusion/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/jwst_deep_space_diffusion/bench.png
```

## GenEval

Run from the repository root. The evaluator generates 100 images on MLU590 and scores them on CPU using the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.69375** on MLU590 and **0.69375** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model jwst_deep_space_diffusion
```
