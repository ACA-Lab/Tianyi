# Ranma Diffusion

Generate a single image on an A100.

```sh
bash tianyi/models/ranma_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/ranma_diffusion/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, PNDMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/tashachan28/ranma_diffusion/tree/ac05508a09239607526a61ffcbe5c9482ffff635) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model ranma_diffusion
```

The archived results give 74/80 correct single-object prompts and 12/20 correct two-object prompts. The mean of the two category accuracies is **0.7625**. [GenEval protocol](../../../evaluation/geneval/README.md)
