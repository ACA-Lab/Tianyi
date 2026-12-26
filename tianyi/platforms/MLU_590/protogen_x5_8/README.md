# Protogen x5.8 on MLU590

[Protogen x5.8](https://huggingface.co/darkstorm2150/Protogen_x5.8_Official_Release/tree/9e9ff27a0b5bbbaaa6aa911532d8cc3624587824) generates images from text with Stable Diffusion. The launcher downloads the Diffusers components from Hugging Face, including the PNDM scheduler configuration.

## Inference

One MLU590 generates a 512 × 512 image in FP16. The [A100 and MLU settings](../../../models/protogen_x5_8/config.json) use PNDM with 50 steps, guidance 7.5 and a seeded CPU generator.

```bash
bash tianyi/platforms/MLU_590/protogen_x5_8/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/protogen_x5_8/bench.png
```

## GenEval

Run from the repository root. The evaluator generates 100 images on MLU590 and scores them on CPU using the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.74375** on MLU590 and **0.74375** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model protogen_x5_8
```
