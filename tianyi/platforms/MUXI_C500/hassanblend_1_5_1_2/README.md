# HassanBlend 1.5.1.2 on MetaX C500

HassanBlend 1.5.1.2 is a Stable Diffusion checkpoint for photorealistic text-to-image generation. C500 and A100 use the same FP16 components, including the VAE. Both generate 512 × 512 images with 20 PNDM steps, guidance 7.5, and a seeded GPU generator.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned Diffusers weights on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [HassanBlend 1.5.1.2 weights](https://huggingface.co/hassanblend/HassanBlend1.5.1.2/tree/c03dc82fb1bda6becfeffbfbf70a6268a08169f4)

```sh
bash tianyi/platforms/MUXI_C500/hassanblend_1_5_1_2/run.sh \
  --prompt 'a photo of a lakeside cabin in morning fog' --seed 42 --output /outputs/cabin.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.60000** on C500 and **0.61875** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model hassanblend_1_5_1_2
```
