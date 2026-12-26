# Timeless Diffusion on MetaX C500

Timeless Diffusion is a Stable Diffusion checkpoint for painterly illustrations. C500 and A100 use the same FP16 components, including the VAE. Both generate 512 × 512 images with 50 PNDM steps, guidance 7.5, and a seeded CPU generator.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned Diffusers weights on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [Timeless Diffusion weights](https://huggingface.co/wavymulder/timeless-diffusion/tree/d0854bb394085c8dec3504a8f85bf69d2e370f40)

```sh
bash tianyi/platforms/MUXI_C500/timeless_diffusion/run.sh \
  --prompt 'a painterly portrait of a traveler with a leather satchel' --seed 42 --output /outputs/traveler.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.53750** on C500 and **0.55000** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model timeless_diffusion
```
