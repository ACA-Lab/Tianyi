# Texture Synthesis SDXL LoRA on MetaX C500

[Texture Synthesis](https://huggingface.co/dog-god/texture-synthesis-sdxl-lora/tree/ac5f85b58ba61efba677220459dd3aa53f5abbd7)
adapts [SDXL 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0)
for top-down texture generation. The [A100 settings](../../../models/texture_synthesis_sdxl_lora/config.json)
use the condensed adapter at scale 1, FP16 weights, 20 Euler steps and guidance
5 at 512 × 512. C500 runs CLIP-G layer normalization in FP32 and rounds
the UNet convolution products to FP16 before adding the bias.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500), set
`MUXI_RENDER_DEVICE` to the assigned card and follow the
[one-time A100 lookup table export](../pyramid_flow_sd3/README.md#inference).
Place `a100-trig.npz` in `outputs/` so C500 can reproduce the initial noise
from each seed. The launcher downloads the model and adapter from Hugging Face.

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
bash tianyi/platforms/MUXI_C500/texture_synthesis_sdxl_lora/run.sh \
  --prompt 'top-down view of weathered oak planks' --seed 42 \
  --output /outputs/oak.png
```

## Evaluation

Keep `TIANYI_ASSET_DIR` set. [GenEval](../../../../evaluation/geneval/README.md)
generates one image for each of the first 100 prompts using seeds 42–141,
then scores them with the CPU detector.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model texture_synthesis_sdxl_lora
```
