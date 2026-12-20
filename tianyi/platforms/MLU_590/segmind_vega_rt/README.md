# Segmind VegaRT on MLU590

[Segmind VegaRT](https://huggingface.co/segmind/Segmind-VegaRT) is a LoRA for fast text-to-image generation. The launcher downloads the [pinned weights](../../../models/segmind_vega_rt/config.json) from Hugging Face and fuses the LoRA into Segmind-Vega.

## Inference

Run from the repository root. Both platforms use FP16, four LCM steps, guidance 0 and a seeded CPU generator. The default output is 1024 × 1024.

```bash
bash tianyi/platforms/MLU_590/segmind_vega_rt/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/segmind_vega_rt/bench.png
```

## GenEval

The evaluator generates 100 images on MLU590 and scores them on CPU using the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.66250** on MLU590 and **0.63750** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model segmind_vega_rt
```
