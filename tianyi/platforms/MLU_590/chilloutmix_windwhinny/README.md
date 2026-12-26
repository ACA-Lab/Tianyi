# ChilloutMix on MLU590

[ChilloutMix](https://huggingface.co/windwhinny/chilloutmix/tree/e0bf5daebbfb76e757baaf4ce88e0c1cc4df7525) is a Stable Diffusion checkpoint for photographic images. Both platforms use the Diffusers release published by windwhinny on Hugging Face.

## Inference

One MLU590 generates a 512 × 512 image in FP16. The [A100 and MLU settings](../../../models/chilloutmix_windwhinny/config.json) use PNDM with 50 steps, guidance 7.5 and a seeded CPU generator.

```bash
bash tianyi/platforms/MLU_590/chilloutmix_windwhinny/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/chilloutmix_windwhinny/bench.png
```

## GenEval

Run from the repository root. The evaluator generates 100 images on MLU590 and scores them on CPU using the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.74375** on MLU590 and **0.76875** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model chilloutmix_windwhinny
```
