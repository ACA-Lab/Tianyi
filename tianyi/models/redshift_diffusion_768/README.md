# Redshift Diffusion 768

Generate an image on one A100.

```sh
bash tianyi/models/redshift_diffusion_768/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/redshift_diffusion_768/bench.png
```

The archived loader used the FP16 Diffusers pipeline with the checkpoint's DDIMScheduler. Its sampling configuration specifies 512 × 512 images, 50 steps, guidance 7.5 and a CPU random generator. [Published model](https://huggingface.co/nitrosocke/redshift-diffusion-768/tree/30b5fd6173c924f9d63a205efd505843938d672d) · [Sampling parameters](config.json)

Run the full 100-prompt GenEval evaluation.

```sh
python3 evaluation/geneval/evaluate.py --model redshift_diffusion_768
```

The archived detector scored 70/80 for single objects and 3/20 for two objects. The mean category accuracy is **0.5125**. [GenEval protocol](../../../evaluation/geneval/README.md)
