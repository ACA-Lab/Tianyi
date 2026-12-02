# Robo Diffusion

Generate a single image on an A100.

```sh
bash tianyi/models/robo_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/robo_diffusion/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, PNDMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/nousr/robo-diffusion/tree/f34081d7b345032399802bde14c8944dc582788f) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model robo_diffusion
```

The archived results give 77/80 correct single-object prompts and 7/20 correct two-object prompts. The mean of the two category accuracies is **0.65625**. [GenEval protocol](../../../evaluation/geneval/README.md)
