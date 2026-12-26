# China Chic Illustration on MLU590

[China Chic Illustration](https://huggingface.co/tilake/China-Chic-illustration/tree/d475cefb689b2145d4f6de0a3d24df4cf4b9db25) creates Chinese-style illustrations from text. The launcher downloads the Diffusers components from Hugging Face.

## Inference

One MLU590 generates a 512 × 512 image in FP16. The [A100 and MLU settings](../../../models/china_chic_illustration/config.json) use PNDM with 50 steps, guidance 7.5 and a seeded CPU generator.

```bash
bash tianyi/platforms/MLU_590/china_chic_illustration/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/china_chic_illustration/bench.png
```

## GenEval

Run from the repository root. The evaluator generates 100 images on MLU590 and scores them on CPU using the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.66250** on MLU590 and **0.66250** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model china_chic_illustration
```
