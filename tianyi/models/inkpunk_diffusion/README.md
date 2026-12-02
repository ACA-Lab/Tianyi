# Inkpunk Diffusion

Generate a single image on an A100.

```sh
bash tianyi/models/inkpunk_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/inkpunk_diffusion/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 20 steps, guidance scale 7.5, PNDMScheduler and a CUDA random generator for 512 × 512 images. [Published model](https://huggingface.co/Envvi/Inkpunk-Diffusion/tree/b491aaca6d312daf751e76dbf2b3eedf8cb91c7b) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model inkpunk_diffusion
```

The archived results give 78/80 correct single-object prompts and 4/20 correct two-object prompts. The mean of the two category accuracies is **0.5875**. [GenEval protocol](../../../evaluation/geneval/README.md)
