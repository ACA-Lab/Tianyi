# SSD-1B Anime v2 on Ascend 910B

Generate a 1024 × 1024 image in 30 steps. The runner downloads the [weights](<https://huggingface.co/furusu/SSD-1B-anime>) from Hugging Face.

```bash
bash tianyi/platforms/Ascend_910B/ssd_1b_anime_v2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/ssd_1b_anime_v2/bench.png
```

Generate and score the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model ssd_1b_anime_v2
```
