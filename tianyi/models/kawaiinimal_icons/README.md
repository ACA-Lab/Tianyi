# Kawaiinimal Icons

Generate a single image on an A100.

```sh
bash tianyi/models/kawaiinimal_icons/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/kawaiinimal_icons/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, PNDMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/proxima/kawaiinimal-icons/tree/ac989f328ec9fae5305dbdc77ec84773cc4e2140) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model kawaiinimal_icons
```

The archived results give 78/80 correct single-object prompts and 6/20 correct two-object prompts. The mean of the two category accuracies is **0.6375**. [GenEval protocol](../../../evaluation/geneval/README.md)
