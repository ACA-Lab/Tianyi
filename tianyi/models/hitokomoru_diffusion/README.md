# Hitokomoru Diffusion

Generate a single image on an A100.

```sh
bash tianyi/models/hitokomoru_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/hitokomoru_diffusion/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, DDIMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/Linaqruf/hitokomoru-diffusion/tree/5a70775f860952982d3353961c3e7b1ad84cc9c1) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model hitokomoru_diffusion
```

The archived results give 72/80 correct single-object prompts and 7/20 correct two-object prompts. The mean of the two category accuracies is **0.625**. [GenEval protocol](../../../evaluation/geneval/README.md)
