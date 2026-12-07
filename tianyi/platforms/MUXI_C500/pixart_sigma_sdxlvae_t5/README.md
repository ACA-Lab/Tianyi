# PixArt-Sigma on MetaX C500

PixArt-Sigma is a text-to-image diffusion transformer. Both platforms use the published Sigma transformer and T5 text encoder in FP16 and decode with the SDXL VAE in FP32. The acceptance runs use 512 × 512 output, 50 DPM-Solver++ steps, guidance 7.5, caption cleaning, resolution binning, and a seeded CPU generator.

## Inference

Build the shared C500 image and select a render node. The launcher downloads both pinned checkpoints on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [T5 and VAE weights](https://huggingface.co/PixArt-alpha/pixart_sigma_sdxlvae_T5_diffusers/tree/2c17b4e85261cd549b4068d086b7c2ba9d468e9f) · [Sigma transformer](https://huggingface.co/PixArt-alpha/PixArt-Sigma-XL-2-1024-MS/tree/e102b3591cc82e97071b8b4cb90d834d0c487207)

```sh
bash tianyi/platforms/MUXI_C500/pixart_sigma_sdxlvae_t5/run.sh \
  --prompt 'a small blue robot walking through a desert' --seed 42 --output /outputs/robot.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.79375** on C500 and **0.76875** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model pixart_sigma_sdxlvae_t5
```
