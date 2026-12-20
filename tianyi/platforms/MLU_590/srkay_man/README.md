# SRKay Man on MLU590

[SRKay Man](https://huggingface.co/Xhaheen/srkay-man_6-1-2022/tree/2f850e80389cace4e47b94381be012c246c19429) is a Stable Diffusion 1.5 checkpoint for portraits. The launcher loads the Diffusers release from Hugging Face.

## Inference

One MLU590 generates a 512 × 512 image in FP16. The [A100 and MLU settings](../../../models/srkay_man/config.json) use PNDM with 50 steps, guidance 7.5 and a seeded CPU generator.

```bash
bash tianyi/platforms/MLU_590/srkay_man/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/srkay_man/bench.png
```

## GenEval

Run from the repository root. The evaluator generates 100 images on MLU590 and scores them on CPU using the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.53750** on MLU590 and **0.51875** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model srkay_man
```
