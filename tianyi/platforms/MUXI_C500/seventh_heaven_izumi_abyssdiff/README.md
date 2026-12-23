# 7th Heaven Izumi Abyssdiff on MetaX C500

[7th Heaven Izumi Abyssdiff](https://huggingface.co/jkgirl/7thHeaven_Izumi_abyssdiff/tree/082f181d241b544ba9c35d80d573dbd107586f5e)
is a Stable Diffusion text-to-image model. Its [ComfyUI workflow](workflow.json)
generates a 608 × 768 latent, scales it to 808 × 1024 with nearest-exact
interpolation and refines it at denoise strength 0.48. Both passes use
15 DPM++ SDE Karras steps, guidance 5 and the same seed.

## Inference

Follow the [MetaX C500 setup](../whitebox_cartoonizer/README.md) and run from
the repository root. The first run downloads the checkpoint and the
[ft-MSE VAE](https://huggingface.co/stabilityai/sd-vae-ft-mse-original)
from Hugging Face at the revisions in [config.json](config.json).
The UNet and CLIP run in FP16. The workflow takes the penultimate CLIP layer
and decodes the final latent in FP32.

```sh
bash tianyi/platforms/MUXI_C500/seventh_heaven_izumi_abyssdiff/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/seventh_heaven_izumi_abyssdiff/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one image for
each of the first 100 prompts with seeds 42–141 and scores the images on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model seventh_heaven_izumi_abyssdiff
```
