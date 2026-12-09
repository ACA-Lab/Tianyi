# Phantasma Anime on MetaX C500

Phantasma Anime is an SDXL LoRA for anime illustrations. C500 uses the
same SDXL Base 1.0 weights, adapter, and inference code as A100. Both
platforms use FP16, 512 × 512 images, 50 Euler steps, guidance 7.5,
CPU-seeded noise and the negative prompt `ugly, messy, bad` from the
model card. [Phantasma Anime weights](https://huggingface.co/alvdansen/phantasma-anime/tree/33903adfa2118d48b30c6048242a27cfe1c60168) · [SDXL Base 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/462165984030d82259a11f4367a4eed129e94a7b)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads both sets of weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/phantasma_anime/run.sh \
  --prompt 'A fox spirit sitting under a red torii gate' --seed 42 \
  --output /outputs/phantasma_anime/fox.png
```

Evaluate the same 100 prompts and seeds used on A100. Using the same
GenEval scorer, C500 scored **0.625** and A100 scored **0.600**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model phantasma_anime
```
