# Modern Disney Diffusion

Generate a single image on an A100.

```sh
bash tianyi/models/mo_di_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/mo_di_diffusion/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, PNDMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/nitrosocke/mo-di-diffusion/tree/e3106d24aa8c37bf856257daea2ae789eabc4d70) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model mo_di_diffusion
```

The archived results give 76/80 correct single-object prompts and 3/20 correct two-object prompts. The mean of the two category accuracies is **0.55**. [GenEval protocol](../../../evaluation/geneval/README.md)
