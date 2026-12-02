# Luna Diffusion

Generate a single image on an A100.

```sh
bash tianyi/models/luna_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/luna_diffusion/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, DDIMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/proximasanfinetuning/luna-diffusion/tree/b119f82f9979a0c3a8310983c3b8991ecd184fb5) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model luna_diffusion
```

The archived results give 79/80 correct single-object prompts and 7/20 correct two-object prompts. The mean of the two category accuracies is **0.66875**. [GenEval protocol](../../../evaluation/geneval/README.md)
