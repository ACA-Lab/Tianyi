# 7th Heaven Izumi Abyssdiff on MLU590

[7th Heaven Izumi Abyssdiff](https://huggingface.co/jkgirl/7thHeaven_Izumi_abyssdiff/tree/082f181d241b544ba9c35d80d573dbd107586f5e) is a Stable Diffusion merge for anime illustrations.
The first run downloads the author's original checkpoint and the [MSE VAE](https://huggingface.co/stabilityai/sd-vae-ft-mse-original) from Hugging Face.

## Inference

The [workflow](../../../models/seventh_heaven_izumi_karras/workflow.json) uses DPM++ SDE Karras, 15 steps, guidance 5 and CLIP skip 2.
It starts at 608 × 768, enlarges the latent to 808 × 1024 with nearest-exact
interpolation and runs a second pass at denoising strength 0.48.

```sh
bash tianyi/platforms/MLU_590/seventh_heaven_izumi_karras/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/izumi.png
```

## GenEval

Run from the repository root. [GenEval](../../../../evaluation/geneval/README.md) uses one image per prompt and seeds 42–141.
The same seed drives both sampling passes.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model seventh_heaven_izumi_karras
```
