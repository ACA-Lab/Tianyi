# SDXL Anime V5.2 on MLU590

[SDXL Anime V5.2](https://huggingface.co/bdsqlsz/stable-diffusion-xl-anime-V5/tree/094e4ca7b4a3ad6ba7a408a0fd347c53e5e49094) generates anime illustrations. The first run downloads the V5.2 checkpoint and the [SDXL 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c) text encoders, tokenizers and configuration files from Hugging Face.

## Inference

Run from the repository root with the shared MLU590 image. The [A100 configuration](../../../models/sdxl_anime_v52/config.json) uses 25 Euler ancestral steps, guidance 7 and a fixed negative prompt at 1024 × 1024. The FP16 pipeline uses the [shared tables](../chronoedit_14b/README.md#inference) for initial noise and NumPy to approximate the subsequent CUDA draws.

```sh
bash tianyi/platforms/MLU_590/sdxl_anime_v52/run.sh \
    --prompt 'a garden after the rain, anime illustration' --seed 42 --output /outputs/sdxl_anime_v52/garden.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model sdxl_anime_v52
```

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts and seeds 42–141. The CPU detector scored **0.7375** on MLU590 images and **0.74375** on A100 images.
