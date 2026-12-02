# Guohua Diffusion

Generate a single image on an A100.

```sh
bash tianyi/models/guohua_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/guohua_diffusion/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, PNDMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/Langboat/Guohua-Diffusion/tree/5f27a521c8d55bdcc9066d45475f2f703c5d3d78) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model guohua_diffusion
```

The archived results give 78/80 correct single-object prompts and 6/20 correct two-object prompts. The mean of the two category accuracies is **0.6375**. [GenEval protocol](../../../evaluation/geneval/README.md)
