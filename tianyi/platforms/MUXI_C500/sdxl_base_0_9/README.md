# Stable Diffusion XL Base 0.9 on MetaX C500

SDXL Base 0.9 generates images from text prompts. C500 and A100 use the same FP16 checkpoint and FP32 VAE decode, with 512 × 512 output, 50 Euler steps, guidance 7.5, and a seeded CPU generator. C500 computes the qualified UNet downsampling convolution in FP32 and returns FP16 activations.

## Inference

Build the shared C500 image and select a render node. Request access to the gated checkpoint on Hugging Face and make the authorized token available through `HF_TOKEN`. The launcher downloads the pinned files on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [Model weights](https://huggingface.co/stabilityai/stable-diffusion-xl-base-0.9/tree/ccb3e0a2bfc06b2c27b38c54684074972c365258)

```sh
bash tianyi/platforms/MUXI_C500/sdxl_base_0_9/run.sh \
  --prompt 'a photograph of a blue bicycle beside a brick wall' --seed 42 --output /outputs/bicycle.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.30000** on C500 and **0.31250** on A100. The shared CPU scorer reproduced both scores on the archived images. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sdxl_base_0_9
```
