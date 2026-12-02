# NAI Anime v1 Curated

The archived A100 run paired the Curated UNet and VAE with the CLIP encoder and tokenizer from Stable Diffusion v1.4. It generated 512 × 512 images in FP16 with 50 DDIM steps, guidance scale 7.5, CLIP skip 2 and a seeded CPU generator. [Model release](https://huggingface.co/NovelAI/nai-anime-v1-curated/tree/83da8a69fbe0df4c44a65b6fd77d21493beb6a09) · [Stable Diffusion v1.4 text components](https://modelscope.cn/models/CompVis/stable-diffusion-v1-4/files?Revision=efa30f2fa1e5c6a8ab652a9950eca66de4db953e) · [Generation settings](config.json)

```bash
bash tianyi/models/nai_anime_v1_curated/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/nai_anime_v1_curated/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.7**, with 76 of 80 single-object prompts and 9 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model nai_anime_v1_curated
```
