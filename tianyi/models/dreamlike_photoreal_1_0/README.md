# Dreamlike Photoreal 1.0

Generate a single image on an A100.

```sh
bash tianyi/models/dreamlike_photoreal_1_0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/dreamlike_photoreal_1_0/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 20 steps, guidance scale 7.5, DDIMScheduler and a CUDA random generator for 512 × 512 images. [Published model](https://huggingface.co/dreamlike-art/dreamlike-photoreal-1.0/tree/16ce9084bcc3688f687f7292536dd1a9d292bed6) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model dreamlike_photoreal_1_0
```

The archived results give 74/80 correct single-object prompts and 3/20 correct two-object prompts. The mean of the two category accuracies is **0.5375**. [GenEval protocol](../../../evaluation/geneval/README.md)
