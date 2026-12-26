# LEGO Minifig XL on MetaX C500

[LEGO Minifig XL](https://huggingface.co/nerijs/lego-minifig-xl/tree/bcc956d2e32379f9990305bb6f3c4ac7e6de0916) is an SDXL LoRA that turns the subject into a plastic minifigure.
The runner prepends `lego minifig of` to the prompt and sets the LoRA strength to 0.8.

## Inference

Follow the [C500 setup](../README.md#setup). The first run downloads the
model and [SDXL base files](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0)
from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/lego_minifig_xl/run.sh \
  --prompt 'a botanist holding a fern' --seed 42 --output /outputs/example.png
```

Sampling uses 50 Euler steps at 1024 × 1024 with guidance 7.5.
The text encoders and UNet use FP16 and the VAE decodes in FP32.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one image per
prompt for the first 100 prompts with CPU seeds 42–141. The CPU detector
scores the images and reports the mean of the two category accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model lego_minifig_xl
```
