# Pony Diffusion V6 XL on MetaX C500

Pony Diffusion V6 XL is an SDXL model for generating illustrations from
text. The A100 and C500 runners use the same weights, 50 Euler steps at
512 × 512, guidance 7.5, an empty negative prompt and a CPU seed. The UNet
and text encoders run in FP16, and the VAE decodes in FP32.
[Diffusers weights](https://huggingface.co/stablediffusionapi/Pony-Diffusion-V6-XL/tree/e4aa34ab663e915113703e0e3ea365a14f0d0e46)

Run from the repository root with the shared C500 image. The first run
downloads the pinned weights.

```sh
bash tianyi/platforms/MUXI_C500/pony_diffusion_v6_xl/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/pony-xl.png
```

The evaluator uses the same 100 GenEval prompts and seeds as A100. Mean
category accuracy was 0.49375 on A100 and 0.48125 on C500.
[GenEval dataset and setup](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model pony_diffusion_v6_xl
```
