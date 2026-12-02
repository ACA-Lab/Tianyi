# Fantassified Icons

Generate a single image on an A100.

```sh
bash tianyi/models/fantassified_icons/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/fantassified_icons/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, DDIMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/proxima/fantassified_icons/tree/84610a6a550ba13e350767c162b4cdfd26872124) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model fantassified_icons
```

The archived results give 80/80 correct single-object prompts and 5/20 correct two-object prompts. The mean of the two category accuracies is **0.625**. [GenEval protocol](../../../evaluation/geneval/README.md)
