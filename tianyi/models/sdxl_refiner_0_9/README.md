# Stable Diffusion XL Refiner 0.9

Accept the research license for both checkpoints and sign in to Hugging Face on the host. The launcher mounts the host Hugging Face cache. [SDXL Base 0.9](https://huggingface.co/stabilityai/stable-diffusion-xl-base-0.9/tree/ccb3e0a2bfc06b2c27b38c54684074972c365258) · [SDXL Refiner 0.9](https://huggingface.co/stabilityai/stable-diffusion-xl-refiner-0.9/tree/0d323015e6c2b957fd8eae8bb4b6b54a04d8ca62)

Generate an image from a text prompt on one A100.

```sh
bash tianyi/models/sdxl_refiner_0_9/run.sh --prompt 'a photo of a bench' --seed 42 --output outputs/sdxl_refiner_0_9/bench.png
```

The base produces a 128 × 128 latent for a 1024 × 1024 image with 50 steps and guidance 5. The refiner receives this latent directly and uses a 50-step schedule with strength 0.3. Each stage starts its CPU generator at the request seed. Both pipelines use their checkpoint schedulers, FP16 variants and Diffusers 0.39.0. [Sampling parameters](config.json)

Run the 100-prompt GenEval evaluation.

```sh
python3 evaluation/geneval/evaluate.py --model sdxl_refiner_0_9
```

The paired A100 and C500 evaluation scored **0.825** on each platform, with 76/80 single-object and 14/20 two-object images correct on both. [GenEval protocol](../../../evaluation/geneval/README.md)
