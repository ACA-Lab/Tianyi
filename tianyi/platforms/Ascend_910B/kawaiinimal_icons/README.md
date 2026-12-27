# Kawaiinimal Icons on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/proxima/kawaiinimal-icons) and [A100 settings](../../../models/kawaiinimal_icons/config.json).

```bash
bash tianyi/platforms/Ascend_910B/kawaiinimal_icons/run.sh --prompt 'a smiling cat icon' --seed 42 --output /outputs/kawaiinimal_icons/cat.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model kawaiinimal_icons
```
