# Fantassified Icons v2

Generate a single image on an A100.

```sh
bash tianyi/models/fantassified_icons_v2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/fantassified_icons_v2/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, DPMSolverMultistepScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/proximasanfinetuning/fantassified_icons_v2/tree/0e24eb05fe95b9acdff7cd1a16a2cd6928646d12) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model fantassified_icons_v2
```

The archived results give 65/80 correct single-object prompts and 1/20 correct two-object prompts. The mean of the two category accuracies is **0.43125**. [GenEval protocol](../../../evaluation/geneval/README.md)
