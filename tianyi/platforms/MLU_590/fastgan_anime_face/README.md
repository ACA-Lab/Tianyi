# FastGAN Few-Shot Anime Face on MLU590

FastGAN Few-Shot Anime Face generates 1024×1024 anime portraits from seeded noise. The A100 and MLU590 runners use the published FastGAN generator and the same FP32 checkpoint. [Checkpoint](https://huggingface.co/huggan/fastgan-few-shot-anime-face/tree/1215d6bb570f1e96962f24cb50f1398a62e12ff7)

```bash
bash tianyi/platforms/MLU_590/fastgan_anime_face/run.sh --seed 42 --count 1 --output-dir /outputs/fastgan_anime_face
```

```bash
python3 evaluation/clean_fid/evaluate_MLU590.py --model fastgan_anime_face
```

Clean-FID and KID compare 100 outputs resized to 64×64 with Lanczos against 1,000 images from the pinned [anime-faces archive](https://huggingface.co/datasets/huggan/anime-faces/tree/67ebcf8c69b45feb3883d695f04227078a6c9da9). [Dataset and scoring](../../../../evaluation/clean_fid/README.md)
