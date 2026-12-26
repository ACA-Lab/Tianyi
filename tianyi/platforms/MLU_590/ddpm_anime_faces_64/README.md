# DDPM Anime Faces 64 on MLU590

This unconditional DDPM samples 64 × 64 anime faces using the original 1,000-step reverse process. The launcher downloads the checkpoint from Hugging Face.

## Inference

The command generates one PNG under `outputs/faces/`. Use `--count` to generate more samples.

```sh
tianyi/platforms/MLU_590/ddpm_anime_faces_64/run.sh \
  --seed 42 --output-dir /outputs/faces
```

## Evaluation

Clean-FID compares 100 generated faces with 120 images from the Hugging Face few-shot anime face dataset. The FID and KID scores are written to `outputs/ddpm_anime_faces_64/clean_fid_mlu590/metrics.json`.

```sh
python3 evaluation/clean_fid/evaluate_MLU590.py --model ddpm_anime_faces_64
```
