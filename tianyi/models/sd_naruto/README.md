# Stable Diffusion Naruto

Generate a single image on an A100.

```sh
bash tianyi/models/sd_naruto/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/sd_naruto/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, PNDMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/lambda/sd-naruto-diffusers/tree/f78b56ea261be610c89058a59a3aa32dd29daac5) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model sd_naruto
```

The archived results give 70/80 correct single-object prompts and 5/20 correct two-object prompts. The mean of the two category accuracies is **0.5625**. [GenEval protocol](../../../evaluation/geneval/README.md)
