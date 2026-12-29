# Z-Anime on Ascend 910B

The runner downloads [Z-Anime and its BF16 Qwen3-4B encoder](https://huggingface.co/SeeSee21/Z-Anime/tree/0f5fb51464638a2f7328a1d74590281e63e1fde2). The [preset](../../../models/z_anime/config.json) uses 40 steps and guidance 4 at 1024 × 1024.

```bash
bash tianyi/platforms/Ascend_910B/z_anime/run.sh --prompt 'a bench under a flowering cherry tree' --seed 42 --output /outputs/z_anime/bench.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model z_anime
```
