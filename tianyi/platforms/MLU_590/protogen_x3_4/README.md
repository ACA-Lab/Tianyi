# Protogen x3.4 on MLU590

[Protogen x3.4](https://huggingface.co/darkstorm2150/Protogen_x3.4_Official_Release/tree/f2e5e212b41ddc7a71a5972346c6b0978bf7b7a2) is a Stable Diffusion model for generating images from text. The launcher loads its Hugging Face Diffusers release directly.

## Inference

One MLU590 generates a 512 × 512 image in FP16. The [A100 and MLU settings](../../../models/protogen_x3_4/config.json) use PNDM with 50 steps, guidance 7.5 and a seeded CPU generator.

```bash
bash tianyi/platforms/MLU_590/protogen_x3_4/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/protogen_x3_4/bench.png
```

## GenEval

Run from the repository root. The evaluator generates 100 images on MLU590 and scores them on CPU using the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.81875** on MLU590 and **0.81875** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model protogen_x3_4
```
