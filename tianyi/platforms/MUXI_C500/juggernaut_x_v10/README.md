# Juggernaut X v10 on MetaX C500

Juggernaut X v10 is an SDXL checkpoint for photorealistic text-to-image generation. C500 and A100 use the same FP16 components, including the VAE, and generate 512 × 512 images with 50 Euler steps, guidance 7.5, and a seeded CPU generator.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned Diffusers weights on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [Juggernaut X v10 weights](https://huggingface.co/RunDiffusion/Juggernaut-X-v10/tree/35e4f3ccbe745c3e1221715d04a452aaa1ee5761)

```sh
bash tianyi/platforms/MUXI_C500/juggernaut_x_v10/run.sh \
  --prompt 'a photograph of a cobblestone street after rain' --seed 42 --output /outputs/street.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.85000** on both C500 and A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model juggernaut_x_v10
```
