# Anime Kawai Diffusion

Generate a single image on an A100.

```sh
bash tianyi/models/anime_kawai_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/anime_kawai_diffusion/bench.png
```

The archived run loaded the Diffusers components in FP16, then used its bundled VAE in FP32 for decoding. It used 50 steps, guidance scale 7.5, DEISMultistepScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/Ojimi/anime-kawai-diffusion/tree/2ed4e298263fa0cae5c0778e6aac303ad907503f) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model anime_kawai_diffusion
```

The archived results give 77/80 correct single-object prompts and 10/20 correct two-object prompts. The mean of the two category accuracies is **0.73125**. [GenEval protocol](../../../evaluation/geneval/README.md)
