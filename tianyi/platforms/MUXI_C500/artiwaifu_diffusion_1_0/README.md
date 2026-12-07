# ArtiWaifu Diffusion 1.0 on MetaX C500

ArtiWaifu Diffusion 1.0 is an SDXL checkpoint for anime-style illustrations. The C500 launcher reuses the A100 FP16 inference code and bundled VAE. Both platforms generate 512 × 512 images with 50 Euler steps, guidance 7.5, and a seeded CPU generator. [Published checkpoint](https://huggingface.co/Eugeoter/artiwaifu-diffusion-1.0/tree/1ac12923bda2291cfce023144efef23453cbeb96)

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned model components from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/artiwaifu_diffusion_1_0/run.sh \
  --prompt 'a quiet seaside town in the afternoon' --seed 42 --output /outputs/town.png
```

## Evaluation

The 100-prompt GenEval run scored **0.74375** on C500 and **0.73750** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model artiwaifu_diffusion_1_0
```
