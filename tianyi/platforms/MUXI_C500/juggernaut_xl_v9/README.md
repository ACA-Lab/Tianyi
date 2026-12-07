# Juggernaut XL v9 on MetaX C500

Juggernaut XL v9 is an SDXL checkpoint for photorealistic text-to-image generation. C500 and A100 load the same FP16 components and decode with the VAE in FP32. Both use 512 × 512 images, 50 DDPM steps with trailing timestep spacing, guidance 7.5, and a seeded CPU generator.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned FP16 weight files on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [Juggernaut XL v9 weights](https://huggingface.co/RunDiffusion/Juggernaut-XL-v9/tree/cf419233522daa0b9ea36c3aff98fa2cab1fb0fb)

```sh
bash tianyi/platforms/MUXI_C500/juggernaut_xl_v9/run.sh \
  --prompt 'a photograph of a stone bridge at sunrise' --seed 42 --output /outputs/bridge.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.85000** on both C500 and A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model juggernaut_xl_v9
```
