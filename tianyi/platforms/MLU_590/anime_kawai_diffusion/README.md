# Anime Kawai Diffusion on MLU590

[Anime Kawai Diffusion](https://huggingface.co/Ojimi/anime-kawai-diffusion/tree/2ed4e298263fa0cae5c0778e6aac303ad907503f) is a Stable Diffusion model for anime illustrations. The first run downloads the checkpoint from Hugging Face.

The [author](https://huggingface.co/Ojimi/anime-kawai-diffusion/blob/2ed4e298263fa0cae5c0778e6aac303ad907503f/README.md) recommends 28 steps, guidance 7.5 and CLIP skip 2. In Diffusers, `clip_skip=1` selects the penultimate text encoder layer. The VAE decodes at 512 × 512 in FP32.

## Inference

```sh
bash tianyi/platforms/MLU_590/anime_kawai_diffusion/run.sh --prompt 'a blue bird on a branch' --seed 42 --output /outputs/anime_kawai_diffusion/sample.png
```

## GenEval

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts and seeds 42–141.
Both platforms draw the initial noise on CPU and use an empty negative prompt.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model anime_kawai_diffusion
```
