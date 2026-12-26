# IconsMI App Icons on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/artificialguybr/IconsMI-AppIconsModelforSD) and [A100 settings](../../../models/iconsmi_app_icons/config.json).

```bash
bash tianyi/platforms/Ascend_910B/iconsmi_app_icons/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/iconsmi_app_icons/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model iconsmi_app_icons
```
