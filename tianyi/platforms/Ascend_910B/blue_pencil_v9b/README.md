# Blue Pencil v9b on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/bluepen5805/blue_pencil) and [A100 settings](../../../models/blue_pencil_v9b/config.json).

```bash
bash tianyi/platforms/Ascend_910B/blue_pencil_v9b/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/blue_pencil_v9b/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model blue_pencil_v9b
```
