# Furry Diffusion

Generate a single image on an A100.

```sh
bash tianyi/models/furry_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/furry_diffusion/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, PNDMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/lunarfish/furrydiffusion/tree/6eea6ada0128435b19920022375336ec42804f0e) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model furry_diffusion
```

The archived results give 47/80 correct single-object prompts and 0/20 correct two-object prompts. The mean of the two category accuracies is **0.29375**. [GenEval protocol](../../../evaluation/geneval/README.md)
