# Nunchaku SDXL on MetaX C500

Nunchaku SDXL generates images with a signed INT4 UNet and rank-32
low-rank projections. C500 unpacks the checkpoint in PyTorch and rounds
each group accumulation to BF16.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and
set `MUXI_RENDER_DEVICE` to the allocated render node. The first run
downloads the [Nunchaku UNet](https://huggingface.co/nunchaku-ai/nunchaku-sdxl)
and [SDXL base components](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0)
from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/nunchaku_sdxl/run.sh \
  --prompt "A photo of a bench" --seed 42 --output /outputs/bench.png
```

The [A100 configuration](../../../models/nunchaku_sdxl/config.json)
uses 768 × 768 images, 30 Euler steps and guidance 5.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts
with seeds 42–141. Both platforms scored **0.5875** mean category accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model nunchaku_sdxl
```
