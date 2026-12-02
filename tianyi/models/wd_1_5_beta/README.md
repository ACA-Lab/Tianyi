# Waifu Diffusion 1.5 Beta

The archived A100 benchmark used the released UNet and CLIP text encoder together with the author-recommended Anime2 VAE. It generated 768 × 768 images in FP16 with 40 v-prediction PNDM steps, guidance scale 7 and a CUDA generator. The 100 frozen GenEval prompts were passed verbatim alongside the fixed negative prompt in the configuration. [Model release](https://huggingface.co/waifu-diffusion/wd-1-5-beta/tree/ec880c81e8b8e6c5a8385b277d4512ee49e068dc) · [Anime2 VAE](https://huggingface.co/hakurei/waifu-diffusion-v1-4/blob/6b239e9a5f0cdeba45131cde0fade1753179da4f/vae/kl-f8-anime2.ckpt) · [Generation settings](config.json)

```bash
bash tianyi/models/wd_1_5_beta/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/wd_1_5_beta/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.7125**, with 74 of 80 single-object prompts and 10 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model wd_1_5_beta
```
