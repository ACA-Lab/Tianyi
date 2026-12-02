# Ghibli Diffusion

Generate a single image on an A100.

```sh
bash tianyi/models/ghibli_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/ghibli_diffusion/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, PNDMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/nitrosocke/Ghibli-Diffusion/tree/7600fd7538c9030fb60fa7bca17bf048c86466b3) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model ghibli_diffusion
```

The archived results give 78/80 correct single-object prompts and 6/20 correct two-object prompts. The mean of the two category accuracies is **0.6375**. [GenEval protocol](../../../evaluation/geneval/README.md)
