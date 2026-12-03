# DDPM Anime Faces 64

Generate 64 × 64 anime faces on one A100. The runner fetches the author’s checkpoint and uses the original 1,000-step DDPM reverse update. [Model and sampler](https://huggingface.co/LittleNyima/ddpm-anime-faces-64/tree/c950b469017adfc9597086c3b534ca345175d5a5)

```sh
GPU_ID=0 bash tianyi/models/ddpm_anime_faces_64/run.sh --seed 42 --output-dir /outputs/ddpm_anime_faces_64
```

The archived evaluation used 100 generated images and all 120 images from the Hugging Face dataset service’s pinned JPEG split, resized to 64 × 64 with Lanczos. FID was **196.6603261276772** and KID was **0.17879209276357322**. The reference split is small and its original sources are incompletely documented. [Reference dataset](https://huggingface.co/datasets/huggan/few-shot-anime-face/tree/07ca20da8baf5a0e04029236a7d9de706e05966b)

```sh
GPU_ID=0 python3 evaluation/clean_fid/evaluate.py --model ddpm_anime_faces_64
```
