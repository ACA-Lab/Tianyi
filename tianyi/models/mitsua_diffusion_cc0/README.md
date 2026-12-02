# Mitsua Diffusion CC0

Generate a single image on an A100.

```sh
bash tianyi/models/mitsua_diffusion_cc0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/mitsua_diffusion_cc0/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, PNDMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/Mitsua/mitsua-diffusion-cc0/tree/e917bbb7437001a1d7c21a910877c1c7c15a6aaf) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model mitsua_diffusion_cc0
```

The archived results give 57/80 correct single-object prompts and 2/20 correct two-object prompts. The mean of the two category accuracies is **0.40625**. [GenEval protocol](../../../evaluation/geneval/README.md)
