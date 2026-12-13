# SDXL-Lightning 4-Step UNet on MLU590

[SDXL-Lightning](https://huggingface.co/ByteDance/SDXL-Lightning/tree/c9a24f48e1c025556787b0c58dd67a091ece2e44) is ByteDance’s distilled text-to-image model.
It replaces the UNet in [SDXL 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c) and generates a 768 × 768 image in four Euler steps with trailing timesteps and guidance 0.

## Inference

Run from the repository root. The first run downloads the base components and four-step UNet from Hugging Face.
The loader assembles the FP16 pipeline on the CPU, then moves it to MLU590 for sampling and decoding.

```sh
bash tianyi/platforms/MLU_590/sdxl_lightning_4step_unet/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/sdxl_lightning_4step_unet/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) runs the first 100 prompts with seeds 42–141.
It uses the [A100 configuration](../../../models/sdxl_lightning_4step_unet/config.json) and draws the initial noise on the MLU.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model sdxl_lightning_4step_unet
```
