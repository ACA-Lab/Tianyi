# Nunchaku SDXL

Generate an image on one A100.

```sh
bash tianyi/models/nunchaku_sdxl/run.sh --prompt 'a photo of a bench' --seed 42 --output outputs/nunchaku_sdxl/bench.png
```

The run loaded the rank-32 INT4 SDXL UNet with Nunchaku 1.0.1 and used the SDXL 1.0 text encoders, tokenizers and VAE. The pipeline ran in BF16 and generated 768 × 768 images with 30 Euler steps, guidance 5 and a CUDA random generator. [Nunchaku checkpoint](https://huggingface.co/nunchaku-ai/nunchaku-sdxl/blob/3d7636b10790029d7f358fc715c1d961a6f1c742/svdq-int4_r32-sdxl.safetensors) · [Nunchaku release](https://github.com/nunchux-ai/nunchaku/releases/tag/v1.0.1) · [SDXL base components](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c) · [Sampling parameters](config.json)

Run the 100-prompt GenEval evaluation.

```sh
python3 evaluation/geneval/evaluate.py --model nunchaku_sdxl
```

The archived detector marked 70/80 single-object and 6/20 two-object images correct. The mean category accuracy is **0.5875**. [GenEval protocol](../../../evaluation/geneval/README.md)
