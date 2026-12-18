# Grapefruit v3.1 on MetaX C500

[Grapefruit v3.1](https://huggingface.co/iZELX1/Grapefruit) is a text-to-image
model based on Stable Diffusion. It uses the CLIP encoder, UNet and VAE from
a single checkpoint. The [A100 settings](../../../models/grapefruit_v3_1/config.json)
use FP16 inference and FP32 VAE decoding, with 50 DDIM steps and guidance
7.5 at 512 × 512.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to the assigned render node. The first run downloads
the checkpoint from Hugging Face and the [SD 1.5 configuration](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5)
from ModelScope.

```sh
bash tianyi/platforms/MUXI_C500/grapefruit_v3_1/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one image for
each of the first 100 prompts with CPU seeds 42–141. The CPU evaluator
averages the single-object and two-object accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model grapefruit_v3_1
```
