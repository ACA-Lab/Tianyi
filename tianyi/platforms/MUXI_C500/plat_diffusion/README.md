# Plat Diffusion on MetaX C500

Plat Diffusion v1.3.1 is a Waifu Diffusion fine-tune for anime illustrations. C500 and A100 use the same FP16 weights, including the VAE. The GenEval configuration uses 512 × 512 images, 50 DDIM steps, guidance 7.5, and a seeded CPU generator.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned Diffusers weights on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [Plat Diffusion weights](https://huggingface.co/p1atdev/plat-diffusion/tree/ad36c1566e3f540fba01738d9f0113bdbe8c91e2)

```sh
bash tianyi/platforms/MUXI_C500/plat_diffusion/run.sh \
  --prompt 'an anime illustration of a seaside railway station' --seed 42 --output /outputs/station.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.25625** on both C500 and A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model plat_diffusion
```
