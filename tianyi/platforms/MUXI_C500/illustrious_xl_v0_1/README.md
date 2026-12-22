# Illustrious XL v0.1 on MetaX C500

[Illustrious XL v0.1](https://huggingface.co/OnomaAIResearch/Illustrious-xl-early-release-v0)
is an SDXL checkpoint for anime illustrations. Both platforms use the
[A100 configuration](../../../models/illustrious_xl_v0_1/config.json)
with FP16 text encoders and UNet, and an FP32 VAE for decoding.

## Inference

[Build the shared image and select a card](../README.md#setup). The first
run downloads the checkpoint and [SDXL base configuration](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0)
from Hugging Face. Sampling uses 50 Euler steps at 512 × 512 with guidance 7.5.

```sh
bash tianyi/platforms/MUXI_C500/illustrious_xl_v0_1/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one image
per prompt for the first 100 prompts with CPU seeds 42–141. The overall
score averages single-object and two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model illustrious_xl_v0_1
```
