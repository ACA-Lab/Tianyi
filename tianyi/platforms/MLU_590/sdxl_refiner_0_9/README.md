# SDXL Base and Refiner 0.9 on MLU590

SDXL Base turns a text prompt into a 128 × 128 latent. The refiner takes that latent directly and decodes a 1024 × 1024 image. Both stages use FP16 and guidance 5. The [shared sampling settings](../../../models/sdxl_refiner_0_9/config.json) give the base 50 steps. At strength 0.3 the refiner runs the last 15 of its 50 steps, starting from the same seed.

## Inference

Accept the terms for [Base 0.9](https://huggingface.co/stabilityai/stable-diffusion-xl-base-0.9) and [Refiner 0.9](https://huggingface.co/stabilityai/stable-diffusion-xl-refiner-0.9) on Hugging Face and sign in before the first download. The launcher fetches both pinned revisions.

Both stages start a fresh CPU generator at the same seed. The base and
refiner run on one MLU590.

```sh
bash tianyi/platforms/MLU_590/sdxl_refiner_0_9/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/sdxl_refiner_0_9/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100
prompts and seeds 42–141. The CPU scorer averages single-object and
two-object accuracy.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model sdxl_refiner_0_9
```
