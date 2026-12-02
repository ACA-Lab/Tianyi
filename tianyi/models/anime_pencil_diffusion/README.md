# Anime Pencil Diffusion

Generate a single image on an A100.

```sh
bash tianyi/models/anime_pencil_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/anime_pencil_diffusion/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 20 steps, guidance scale 7.5, DDIMScheduler and a CUDA random generator for 512 × 512 images. [Published model](https://huggingface.co/yehiaserag/anime-pencil-diffusion/tree/3f9b86b54e092a86012df06e172f9f152c2b7edf) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model anime_pencil_diffusion
```

The archived results give 76/80 correct single-object prompts and 7/20 correct two-object prompts. The mean of the two category accuracies is **0.65**. [GenEval protocol](../../../evaluation/geneval/README.md)
