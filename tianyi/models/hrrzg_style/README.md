# HRRZG Style

Generate a single image on an A100.

```sh
bash tianyi/models/hrrzg_style/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/hrrzg_style/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, PNDMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/TheLastBen/hrrzg-style-768px/tree/1e89acb1c0faeb7878a589a7c2da979ffaa757f7) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model hrrzg_style
```

The archived results give 74/80 correct single-object prompts and 6/20 correct two-object prompts. The mean of the two category accuracies is **0.6125**. [GenEval protocol](../../../evaluation/geneval/README.md)
