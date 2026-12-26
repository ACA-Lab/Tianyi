# Taiyi Stable Diffusion 1B Anime Chinese v0.1 on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/IDEA-CCNL/Taiyi-Stable-Diffusion-1B-Anime-Chinese-v0.1) and [A100 settings](../../../models/taiyi_sd_1b_anime_chinese/config.json).

```bash
bash tianyi/platforms/Ascend_910B/taiyi_sd_1b_anime_chinese/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/taiyi_sd_1b_anime_chinese/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model taiyi_sd_1b_anime_chinese
```
