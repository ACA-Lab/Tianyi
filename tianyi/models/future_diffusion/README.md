# Future Diffusion

Generate a single image on an A100.

```sh
bash tianyi/models/future_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/future_diffusion/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, DDIMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/nitrosocke/Future-Diffusion/tree/dd9e03cd81a14d8b23db10ecd66ac22c4e5bd064) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model future_diffusion
```

The archived results give 78/80 correct single-object prompts and 9/20 correct two-object prompts. The mean of the two category accuracies is **0.7125**. [GenEval protocol](../../../evaluation/geneval/README.md)
