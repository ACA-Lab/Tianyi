# Basil Mix

Generate a single image on an A100.

```sh
bash tianyi/models/basil_mix/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/basil_mix/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, PNDMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/nuigurumi/basil_mix/tree/f2f4a8eb662416f9242e46d6df988157b04c9b7b) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model basil_mix
```

The archived results give 77/80 correct single-object prompts and 11/20 correct two-object prompts. The mean of the two category accuracies is **0.75625**. [GenEval protocol](../../../evaluation/geneval/README.md)
