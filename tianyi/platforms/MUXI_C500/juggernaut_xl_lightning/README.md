# Juggernaut XL Lightning on MetaX C500

Juggernaut XL Lightning generates images from text with a few SDXL denoising
steps. The [author's example](https://huggingface.co/RunDiffusion/Juggernaut-XL-Lightning/blob/9c35e7ca1112b7e567ae7b24400b83935909916d/README.md)
uses six DPM-Solver steps with Karras sigmas, guidance 1.8 and 1024 × 1024
output. The runner loads the Diffusers components in FP16 and decodes
images with the VAE in FP32.

## Inference

Build the [shared C500 image](../README.md#setup)
and set `MUXI_RENDER_DEVICE` to your card's render node. The first run
downloads the [model weights](https://huggingface.co/RunDiffusion/Juggernaut-XL-Lightning/tree/9c35e7ca1112b7e567ae7b24400b83935909916d)
from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/juggernaut_xl_lightning/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/juggernaut_xl_lightning/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/MUXI_C500.md#juggernaut-xl-lightning-on-c500)
uses the first 100 prompts with CPU seeds 42–141. The A100 and C500 runs both
scored **0.875** with the six-step configuration.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model juggernaut_xl_lightning
```
