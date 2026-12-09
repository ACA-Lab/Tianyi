# Waifu Diffusion XL Aesthetic 0.9 on MetaX C500

Waifu Diffusion XL Aesthetic 0.9 is an anime text-to-image model based on
SDXL. Both platforms use the Aesthetic 0.9 U-Net and the SDXL 1.0 text
encoders and VAE. The shared inference code uses FP16, 512 × 512 images,
50 Euler steps, guidance 7.5 and a CPU generator.
[Waifu Diffusion XL weights](https://huggingface.co/Birchlabs/waifu-diffusion-xl-unofficial/tree/e3e9ec8d0609b2f8f4e340644454ab95fe2a9fe8) · [SDXL components](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/462165984030d82259a11f4367a4eed129e94a7b)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/waifu_diffusion_xl/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/waifu_diffusion_xl/bench.png
```

The evaluation uses the same 100 prompts and seeds as A100. With the
same GenEval scorer, C500 scored **0.54375** and A100 scored **0.56875**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model waifu_diffusion_xl
```
