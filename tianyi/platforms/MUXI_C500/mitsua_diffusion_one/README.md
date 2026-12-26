# Mitsua Diffusion One on MetaX C500

Mitsua Diffusion One is the successor to Mitsua Diffusion CC0 and uses a pretrained OpenCLIP ViT-H/14 text encoder. C500 and A100 use the same FP16 components and generate 512 × 512 images with 50 PNDM steps, guidance 7.5, and a seeded CPU generator.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned Diffusers weights on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [Mitsua Diffusion One weights](https://huggingface.co/Mitsua/mitsua-diffusion-one/tree/b20d3b7fcce1d3bf8a209e7c2202ad2d2f21a1cc)

```sh
bash tianyi/platforms/MUXI_C500/mitsua_diffusion_one/run.sh \
  --prompt 'an illustration of a sailing boat leaving a harbor' --seed 42 --output /outputs/harbor.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.41250** on C500 and **0.41875** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model mitsua_diffusion_one
```
