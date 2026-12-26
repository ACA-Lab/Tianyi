# SD VAE FT-EMA Original on MetaX C500

Stable Diffusion 1.5 uses Stability AI's fine-tuned EMA VAE to decode
the generated latents. The launcher reuses the A100 pipeline with the original
SD1.5 EMA-only checkpoint and public OpenAI CLIP ViT-L/14. It generates 512 × 512
images in FP16 with 20 UniPC steps, linspace timesteps, guidance 7, and a GPU
seed generator. [VAE checkpoint](https://huggingface.co/stabilityai/sd-vae-ft-ema-original/tree/e21db4dc8d4f2675c2ffef479c4c893e83bceada) · [SD1.5 base](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14) · [CLIP](https://huggingface.co/openai/clip-vit-large-patch14/tree/32bd64288804d66eefd0ccbe215aa642df71cc41)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render
node. The runner downloads the public weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/sd_vae_ft_ema_original/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

On the same 100 GenEval prompts, C500 scored **0.61875** and A100 scored
**0.61875**. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sd_vae_ft_ema_original
```
