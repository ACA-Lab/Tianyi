# SD Anime Futuristic Armor on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/Akumetsu971/SD_Anime_Futuristic_Armor) and [A100 settings](../../../models/sd_anime_futuristic_armor/config.json).

```bash
bash tianyi/platforms/Ascend_910B/sd_anime_futuristic_armor/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/sd_anime_futuristic_armor/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model sd_anime_futuristic_armor
```
