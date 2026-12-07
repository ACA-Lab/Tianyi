# TencentARC Flux-Mini on MetaX C500

Flux-Mini uses a distilled 3.2B transformer with the FLUX.1-dev text encoders, scheduler, and VAE. Both platforms use BF16 inference, FP32 VAE decoding, 512 × 512 images, 20 Flow Match Euler steps, guidance 3.5, a 512-token limit, and a seeded CPU generator.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the weights and the author's architecture from the pinned release. [C500 setup](../whitebox_cartoonizer/README.md) · [Flux-Mini release](https://huggingface.co/TencentARC/flux-mini/tree/ecd985ffc2f074c69cfbb3d8f8eb7dfd78f31867) · [FLUX.1-dev base](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)

```sh
bash tianyi/platforms/MUXI_C500/tencent_flux_mini/run.sh \
  --prompt 'a photo of a blue enamel teapot' --seed 42 --output /outputs/teapot.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.43125** on both platforms. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model tencent_flux_mini
```
