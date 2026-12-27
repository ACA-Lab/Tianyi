# NAI Anime v1 Full on Ascend 910B

Use the [full checkpoint](https://huggingface.co/NovelAI/nai-anime-v1-full) with the [SD 1.4 text encoder and tokenizer](https://modelscope.cn/models/CompVis/stable-diffusion-v1-4). The [sampler](../../../models/nai_anime_v1_full/config.json) runs 20 DDIM steps with CLIP skip 2.

```bash
bash tianyi/platforms/Ascend_910B/nai_anime_v1_full/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/nai_anime_v1_full/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model nai_anime_v1_full
```
