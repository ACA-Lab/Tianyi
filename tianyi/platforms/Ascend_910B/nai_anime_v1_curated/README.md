# NAI Anime v1 Curated on Ascend 910B

The [NAI Anime checkpoint](https://huggingface.co/NovelAI/nai-anime-v1-curated) uses the [SD 1.4 text encoder and tokenizer](https://modelscope.cn/models/CompVis/stable-diffusion-v1-4). Sampling uses [50 DDIM steps and CLIP skip 2](../../../models/nai_anime_v1_curated/config.json).

```bash
bash tianyi/platforms/Ascend_910B/nai_anime_v1_curated/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/nai_anime_v1_curated/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model nai_anime_v1_curated
```
