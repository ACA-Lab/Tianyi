# Elden Ring Diffusion

Generate a single image on an A100.

```sh
bash tianyi/models/elden_ring_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/elden_ring_diffusion/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, PNDMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/nitrosocke/elden-ring-diffusion/tree/9a62d6f236829197d4aa9f314c7e488cbe3531d1) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model elden_ring_diffusion
```

The archived results give 77/80 correct single-object prompts and 8/20 correct two-object prompts. The mean of the two category accuracies is **0.68125**. [GenEval protocol](../../../evaluation/geneval/README.md)
