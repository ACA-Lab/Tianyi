# Fantassified Icons on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/proxima/fantassified_icons) and [A100 settings](../../../models/fantassified_icons/config.json).

```bash
bash tianyi/platforms/Ascend_910B/fantassified_icons/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/fantassified_icons/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model fantassified_icons
```
