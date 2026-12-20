# Tron Legacy Diffusion on MLU590

[Tron Legacy Diffusion](https://huggingface.co/dallinmackay/Tron-Legacy-diffusion/tree/bd23ff9056fdda0615ed8346632353a2b0282699) generates text-prompted scenes with glowing lines and dark backgrounds. The launcher downloads the Diffusers checkpoint from Hugging Face.

## Inference

One MLU590 generates a 512 × 512 image in FP16. The [A100 and MLU settings](../../../models/tron_legacy_diffusion/config.json) use PNDM with 50 steps, guidance 7.5 and a seeded CPU generator.

```bash
bash tianyi/platforms/MLU_590/tron_legacy_diffusion/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/tron_legacy_diffusion/bench.png
```

## GenEval

Run from the repository root. The evaluator generates 100 images on MLU590 and scores them on CPU using the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.60000** on MLU590 and **0.60000** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model tron_legacy_diffusion
```
