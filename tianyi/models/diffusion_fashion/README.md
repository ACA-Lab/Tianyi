# Diffusion Fashion

Generate a single image on an A100.

```sh
bash tianyi/models/diffusion_fashion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/diffusion_fashion/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, PNDMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/MohamedRashad/diffusion_fashion/tree/ec8815076d476ca606aa1b76219edeb02497d5b8) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model diffusion_fashion
```

The archived results give 76/80 correct single-object prompts and 8/20 correct two-object prompts. The mean of the two category accuracies is **0.675**. [GenEval protocol](../../../evaluation/geneval/README.md)
