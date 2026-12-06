# DDPM Anime Faces 64 on MLU590

This DDPM samples 64 × 64 anime faces.

~~~sh
tianyi/platforms/MLU_590/ddpm_anime_faces_64/run.sh \
  --seed 42 --output-dir /outputs/faces
python3 evaluation/clean_fid/evaluate_MLU590.py --model ddpm_anime_faces_64
~~~

The evaluation compares generated and reference faces using Clean-FID.
