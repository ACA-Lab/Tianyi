# Tiny-SD on MLU590

[Tiny-SD](https://huggingface.co/segmind/tiny-sd/tree/cad0bd7495fa6c4bcca01b19a723dc91627fe84f) is a compact text-to-image model based on Stable Diffusion 1.4. The launcher loads the pruned UNet, CLIP text encoder and VAE from Hugging Face.

## Inference

One MLU590 generates a 512 × 512 image in FP16. The [A100 and MLU settings](../../../models/tiny_sd/config.json) use multistep DPM-Solver with 50 steps, guidance 7.5 and a seeded CPU generator.

```bash
bash tianyi/platforms/MLU_590/tiny_sd/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/tiny_sd/bench.png
```

## GenEval

Run from the repository root. The evaluator generates 100 images on MLU590 and scores them on CPU using the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.68750** on MLU590 and **0.68750** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model tiny_sd
```
