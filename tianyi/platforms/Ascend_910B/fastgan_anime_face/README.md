# FastGAN Anime Face on Ascend 910B

Generate a 1024 × 1024 image with the [HugGAN checkpoint](https://huggingface.co/huggan/fastgan-few-shot-anime-face/tree/1215d6bb570f1e96962f24cb50f1398a62e12ff7).

```bash
bash tianyi/platforms/Ascend_910B/fastgan_anime_face/run.sh --seed 42 --output-dir /outputs/fastgan_anime_face
```

Compare 100 samples with 1,000 anime portraits at 64 × 64 using Clean-FID and KID.

```bash
python3 -m evaluation.clean_fid.evaluate_ascend910b --model fastgan_anime_face
```
