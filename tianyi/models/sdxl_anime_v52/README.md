# SDXL Anime V5.2

Generate an image on one A100.

```sh
bash tianyi/models/sdxl_anime_v52/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/sdxl_anime_v52/bench.png
```

The archived run loaded `sd_xl_anime_V52.safetensors` and the two text encoders and tokenizers from SDXL 1.0. It used Euler ancestral discrete sampling in FP16, 25 steps, guidance 7 and a CUDA generator at 1024 × 1024. [Published checkpoint](https://huggingface.co/bdsqlsz/stable-diffusion-xl-anime-V5/tree/094e4ca7b4a3ad6ba7a408a0fd347c53e5e49094) · [SDXL base](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c) · [Sampling parameters](config.json)

Run the 100-prompt GenEval evaluation.

```sh
python3 evaluation/geneval/evaluate.py --model sdxl_anime_v52
```

The archived detector marked 75/80 single-object and 11/20 two-object images correct. The mean category accuracy is **0.74375**. [GenEval protocol](../../../evaluation/geneval/README.md)
