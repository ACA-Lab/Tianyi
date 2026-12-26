# Shakker FLUX.1-dev ControlNet Union Pro 2.0 on MetaX C500

[Union Pro 2.0](https://huggingface.co/Shakker-Labs/FLUX.1-dev-ControlNet-Union-Pro-2.0)
guides FLUX.1-dev with a control image. This example fits the author's
Canny image to 512 × 768 with Lanczos resampling and uses the
[A100 sampling settings](../../../models/shakker_flux_union_pro_2/config.json).

## Inference

Build the [shared C500 image](../README.md#setup) and set
`MUXI_RENDER_DEVICE` to the allocated render node. The loader fetches
the ControlNet and Canny image from Hugging Face and
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope.

```sh
bash tianyi/platforms/MUXI_C500/shakker_flux_union_pro_2/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The BF16 pipeline uses model CPU offload. The launcher enables MACA's
A100-compatible random stream so the VAE and diffusion sampler draw
from the same seeded generator in that order.

## Evaluation

Run [GenEval](../../../../evaluation/geneval/MUXI_C500.md#shakker-flux-union-pro-20-on-c500)
with the same Canny image for all 100 prompts.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shakker_flux_union_pro_2
```
