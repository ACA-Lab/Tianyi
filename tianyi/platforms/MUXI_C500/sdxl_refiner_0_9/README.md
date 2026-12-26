# Stable Diffusion XL Refiner 0.9 on MetaX C500

SDXL Base 0.9 turns a text prompt into a latent, and Refiner 0.9 denoises that latent before decoding the final 1024 × 1024 image. Both platforms use the same FP16 checkpoints, sampling settings, and CPU seed for each stage. [Base checkpoint](https://huggingface.co/stabilityai/stable-diffusion-xl-base-0.9/tree/ccb3e0a2bfc06b2c27b38c54684074972c365258) · [Refiner checkpoint](https://huggingface.co/stabilityai/stable-diffusion-xl-refiner-0.9/tree/0d323015e6c2b957fd8eae8bb4b6b54a04d8ca62) · [Sampling settings](../../../models/sdxl_refiner_0_9/config.json)

Accept the terms for both checkpoints on Hugging Face. Set `HF_TOKEN` and `MUXI_RENDER_DEVICE`, then run from the repository root. [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)

```sh
bash tianyi/platforms/MUXI_C500/sdxl_refiner_0_9/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/sdxl_refiner_0_9/bench.png
```

Run the paired 100-prompt GenEval configuration. The two-stage workflow scored **0.825** on both A100 and C500. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sdxl_refiner_0_9
```
