# Mitsua Diffusion CC0 on MetaX C500

Mitsua Diffusion CC0 is a text-to-image diffusion model with a UNet trained on CC0 and public-domain images and images used with permission. C500 and A100 use the same FP16 components and generate 512 × 512 images with 50 PNDM steps, guidance 7.5, and a seeded CPU generator.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned Diffusers weights on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [Mitsua Diffusion CC0 weights](https://huggingface.co/Mitsua/mitsua-diffusion-cc0/tree/e917bbb7437001a1d7c21a910877c1c7c15a6aaf)

```sh
bash tianyi/platforms/MUXI_C500/mitsua_diffusion_cc0/run.sh \
  --prompt 'a watercolor of a lighthouse on a rocky shore' --seed 42 --output /outputs/lighthouse.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.40625** on both C500 and A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model mitsua_diffusion_cc0
```
