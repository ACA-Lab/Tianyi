# Apple SDXL Base on MetaX C500

This text-to-image model uses the [SDXL Base 1.0 weights](https://modelscope.cn/models/stabilityai/stable-diffusion-xl-base-1.0/files?Revision=430c0c115c292c1ff9d91bb78f9b66a91fc7f77a)
linked in [Apple's Core ML model card](https://huggingface.co/apple/coreml-stable-diffusion-xl-base).
The first run downloads the same Diffusers FP16 files as the
[A100 runner](../../../models/apple_sdxl_base_cuda/README.md).

## Inference

Follow the [C500 setup](../whitebox_cartoonizer/README.md), then run from
the repository root. The sampler uses 30 Euler steps, guidance 7.5 and the
SDXL invisible watermark. The VAE decodes the 1024 × 1024 image in FP32.

```sh
bash tianyi/platforms/MUXI_C500/apple_sdxl_base_cuda/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/sdxl.png
```

## Evaluation

Run [GenEval](../../../../evaluation/geneval/README.md) on the first 100 prompts
with seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model apple_sdxl_base_cuda
```
