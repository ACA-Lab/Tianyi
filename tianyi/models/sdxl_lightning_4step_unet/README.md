# SDXL-Lightning 4-Step UNet

Generate an image on one A100.

```sh
bash tianyi/models/sdxl_lightning_4step_unet/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/sdxl_lightning_4step_unet/bench.png
```

The archived run loaded the four-step UNet into the SDXL 1.0 pipeline and used trailing Euler timesteps. It generated at 768 × 768 in FP16 with four steps, guidance 0 and a CUDA generator. The score covers `sdxl_lightning_4step_unet.safetensors`. [Lightning checkpoint](https://huggingface.co/ByteDance/SDXL-Lightning/tree/c9a24f48e1c025556787b0c58dd67a091ece2e44) · [SDXL base](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c) · [Sampling parameters](config.json)

Run all 100 GenEval prompts and score the images.

```sh
python3 evaluation/geneval/evaluate.py --model sdxl_lightning_4step_unet
```

The archived detector marked 78/80 single-object and 11/20 two-object images correct. The mean category accuracy is **0.7625**. [GenEval protocol](../../../evaluation/geneval/README.md)
