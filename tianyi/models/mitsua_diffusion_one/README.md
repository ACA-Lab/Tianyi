# Mitsua Diffusion One

Generate a single image on an A100.

```sh
bash tianyi/models/mitsua_diffusion_one/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/mitsua_diffusion_one/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, PNDMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/Mitsua/mitsua-diffusion-one/tree/b20d3b7fcce1d3bf8a209e7c2202ad2d2f21a1cc) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model mitsua_diffusion_one
```

The archived results give 55/80 correct single-object prompts and 3/20 correct two-object prompts. The mean of the two category accuracies is **0.41875**. [GenEval protocol](../../../evaluation/geneval/README.md)
