# Gf_style on MetaX C500

[Gf_style](https://huggingface.co/xiaolxl/Gf_style) is a Stable Diffusion 1.5
checkpoint for anime illustrations. It generates a 504 × 320 image, doubles
the latent resolution and refines the image at 1008 × 640. Both passes use
DDIM with guidance 7. The second pass uses a denoising strength of 0.7.

## Inference

Follow the [C500 setup](../README.md#setup). The runner downloads the
checkpoint and the [MSE VAE](https://huggingface.co/stabilityai/sd-vae-ft-mse)
from Hugging Face. It applies the quality prefix from [config.json](config.json).

```sh
bash tianyi/platforms/MUXI_C500/gf_style/run.sh \
  --prompt 'a lighthouse above the sea' --seed 42 --output /outputs/sample.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) scores the first 100 prompts.
Both DDIM passes start from the same CPU seed for each prompt.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model gf_style
```
