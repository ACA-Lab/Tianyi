# NAI Anime v1 Curated

NAI Anime v1 Curated generates anime-style images from text. The shared loader uses the published NAI UNet and VAE with the Stable Diffusion 1.4 CLIP encoder and tokenizer. [NAI weights](https://huggingface.co/NovelAI/nai-anime-v1-curated/tree/83da8a69fbe0df4c44a65b6fd77d21493beb6a09) · [SD 1.4 text components](https://modelscope.cn/models/CompVis/stable-diffusion-v1-4)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to your allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/nai_anime_v1_curated/run.sh \
  --prompt 'an anime landscape with a stone bridge' --seed 42 --output /outputs/nai.png
```

GenEval runs on both platforms with FP16 components, 512 × 512 images, 50 DDIM steps, guidance 7.5, clip skip 2 and CPU seeds 42–141. With the same scorer, the 100 archived images scored 0.70625 on C500 and 0.70000 on A100. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model nai_anime_v1_curated
```
