# AniReal on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/Hosioka/AniReal) and [A100 settings](../../../models/anireal/config.json).

```bash
bash tianyi/platforms/Ascend_910B/anireal/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/anireal/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model anireal
```
