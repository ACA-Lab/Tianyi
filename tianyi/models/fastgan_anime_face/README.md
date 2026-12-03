# FastGAN Few-Shot Anime Face

Generate 1024 × 1024 anime portraits on one A100 with the original HugGAN generator. [Model](https://huggingface.co/huggan/fastgan-few-shot-anime-face)

```sh
GPU_ID=0 bash tianyi/models/fastgan_anime_face/run.sh --seed 42 --output-dir /outputs/fastgan_anime_face
```

The archived evaluation resized 100 generated images to 64 × 64 with Lanczos and compared them with 1,000 images from the pinned anime-faces archive. It reported FID **219.8579034898515** and KID **0.2327995361032198**. [Reference dataset](https://huggingface.co/datasets/huggan/anime-faces/tree/67ebcf8c69b45feb3883d695f04227078a6c9da9)

```sh
GPU_ID=0 python3 evaluation/clean_fid/evaluate.py --model fastgan_anime_face
```
