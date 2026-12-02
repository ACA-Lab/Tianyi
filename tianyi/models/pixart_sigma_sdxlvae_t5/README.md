# PixArt-Sigma SDXL-VAE T5

Generate 512 × 512 images from text on one NVIDIA A100 with the released T5 encoder and SDXL VAE. The archive paired those components with the transformer from the author's PixArt-Sigma XL/2 1024 MS release, loaded through PixArtAlphaPipeline. The archived run used FP16, 50 DPM-Solver multistep steps, guidance scale 7.5 and a seeded CPU generator. The VAE decoded in FP32. Caption cleaning uses Beautiful Soup 4.12.3 and ftfy. [Model release](https://huggingface.co/PixArt-alpha/pixart_sigma_sdxlvae_T5_diffusers/tree/2c17b4e85261cd549b4068d086b7c2ba9d468e9f) · [Transformer release](https://huggingface.co/PixArt-alpha/PixArt-Sigma-XL-2-1024-MS/tree/e102b3591cc82e97071b8b4cb90d834d0c487207) · [Generation settings](config.json)

```bash
bash tianyi/models/pixart_sigma_sdxlvae_t5/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/pixart_sigma_sdxlvae_t5/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.76875**, with 79 of 80 single-object prompts and 11 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model pixart_sigma_sdxlvae_t5
```
