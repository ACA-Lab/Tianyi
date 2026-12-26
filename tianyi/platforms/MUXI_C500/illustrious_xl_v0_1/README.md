# Illustrious XL v0.1 on MetaX C500

[Illustrious XL v0.1](https://huggingface.co/OnomaAIResearch/Illustrious-xl-early-release-v0/tree/dca0dac303e6dc4b0c31d8001bc685b89b5d0204) is an SDXL checkpoint for anime illustrations.
The sampler draws the initial noise and the noise at each step from the CPU generator.

## Inference

Follow the [C500 setup](../README.md#setup). The first run downloads the
model and [SDXL base files](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0)
from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/illustrious_xl_v0_1/run.sh \
  --prompt 'a lighthouse on a rocky island at dusk' --seed 42 --output /outputs/example.png
```

Sampling uses 24 Euler ancestral steps at 512 × 512 with guidance 7.5.
The text encoders and UNet use FP16 and the VAE decodes in FP32.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one image per
prompt for the first 100 prompts with CPU seeds 42–141. The CPU detector
scores the images and reports the mean of the two category accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model illustrious_xl_v0_1
```
