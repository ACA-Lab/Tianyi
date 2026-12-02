# IconsMI App Icons

Generate an image on one A100.

```sh
bash tianyi/models/iconsmi_app_icons/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/iconsmi_app_icons/bench.png
```

The archived loader used the FP16 Diffusers pipeline with the checkpoint's PNDMScheduler. Its sampling configuration specifies 512 × 512 images, 50 steps, guidance 7.5 and a CPU random generator. [Published model](https://huggingface.co/artificialguybr/IconsMI-AppIconsModelforSD/tree/9f968d4ef7d6d5615447b2815d5c8e3b516e4062) · [Sampling parameters](config.json)

Run the full 100-prompt GenEval evaluation.

```sh
python3 evaluation/geneval/evaluate.py --model iconsmi_app_icons
```

The archived detector scored 76/80 for single objects and 6/20 for two objects. The mean category accuracy is **0.625**. [GenEval protocol](../../../evaluation/geneval/README.md)
