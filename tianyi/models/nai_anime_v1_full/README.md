# NAI Anime v1 Full

The archived A100 run used the released UNet and VAE with the CLIP encoder and tokenizer from Stable Diffusion v1.4. It generated 512 × 512 images in FP16 with 20 DDIM steps, guidance scale 7.5 and a seeded CUDA generator. [Model release](https://huggingface.co/NovelAI/nai-anime-v1-full/tree/f25b77fd9f1772b5cd875ce012db2c7fa05b9744) · [Stable Diffusion v1.4 components](https://modelscope.cn/models/CompVis/stable-diffusion-v1-4/files?Revision=efa30f2fa1e5c6a8ab652a9950eca66de4db953e) · [Generation settings](config.json)

```bash
bash tianyi/models/nai_anime_v1_full/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/nai_anime_v1_full/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.6875**, with 74 of 80 single-object prompts and 9 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model nai_anime_v1_full
```
