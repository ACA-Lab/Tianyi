# FLUX 90s Anime Art LoRA on Ascend 910B

Use [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) with the [LoRA from Hugging Face](https://huggingface.co/glif/90s-anime-art) and [A100 settings](../../../models/glif_90s_anime/config.json).

```bash
bash tianyi/platforms/Ascend_910B/glif_90s_anime/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/glif_90s_anime/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model glif_90s_anime
```
