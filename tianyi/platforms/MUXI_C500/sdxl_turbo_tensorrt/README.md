# SDXL Turbo TensorRT export on MetaX C500

SDXL Turbo generates 512 × 512 images from text in four Euler Ancestral
steps. C500 runs the two CLIP encoders and UNet from the
[published ONNX export](https://huggingface.co/stabilityai/sdxl-turbo-tensorrt)
with PyTorch operators. The [base checkpoint](https://huggingface.co/stabilityai/sdxl-turbo)
supplies both tokenizers, the scheduler and the FP32 VAE.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and
set `MUXI_RENDER_DEVICE` to the allocated render node. The first run
downloads the [A100 revisions](../../../models/sdxl_turbo_tensorrt/config.json)
from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/sdxl_turbo_tensorrt/run.sh \
  --prompt "A photo of a bench" --seed 42 --output /outputs/bench.png
```

The UNet runs one conditional sample at guidance 0. The scheduler uses
timesteps 999, 749, 499 and 249. The decoder rescales latents by 1/0.13025
before the FP32 VAE pass.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) scores 100 prompts with
seeds 42–141 using the CPU detector. The mean category accuracy was
**0.89375** on C500 and **0.90000** on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sdxl_turbo_tensorrt
```
