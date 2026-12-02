# Marvel What If Diffusion

Generate a single image on an A100.

```sh
bash tianyi/models/marvel_what_if_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/marvel_what_if_diffusion/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, PNDMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/ItsJayQz/Marvel_WhatIf_Diffusion/tree/70f55f90c76eea72a14a5c08446959c53ec9580e) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model marvel_what_if_diffusion
```

The archived results give 75/80 correct single-object prompts and 3/20 correct two-object prompts. The mean of the two category accuracies is **0.54375**. [GenEval protocol](../../../evaluation/geneval/README.md)
