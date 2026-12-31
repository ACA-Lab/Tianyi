# DDPM Anime Faces 64 on Ascend 910B

Generate one 64 × 64 image in 1,000 steps with the [Hugging Face checkpoint](https://huggingface.co/LittleNyima/ddpm-anime-faces-64) and [A100 settings](../../../models/ddpm_anime_faces_64/config.json).

```bash
bash tianyi/platforms/Ascend_910B/ddpm_anime_faces_64/run.sh --seed 42 --output-dir /outputs/ddpm_anime_faces_64
```

Compare 100 samples with the 120 [Few-shot Anime Face](https://huggingface.co/datasets/huggan/few-shot-anime-face) images at 64 × 64. FID and KID were 196.7714 and 0.178962 on 910B, compared with 196.6603 and 0.178792 on A100.

```bash
python3 -m evaluation.clean_fid.evaluate_ascend910b --model ddpm_anime_faces_64
```
