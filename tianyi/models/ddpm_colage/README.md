# Colage DDPM

Generate 256 × 256 illustrations on one A100 using the author’s checkpoint and 1,000 DDPM steps. [Model](https://huggingface.co/Dumoura/ddpm-celebahq-finetuned-colage-2epochs)

```sh
GPU_ID=0 bash tianyi/models/ddpm_colage/run.sh --seed 42 --output-dir /outputs/ddpm_colage
```

The archived Clean-FID evaluation used 100 generated images and 333 reference illustrations resized to 256 × 256 with Lanczos. FID was **284.1429297045225** and KID was **0.20829214401830812**. The training set was used for overlap screening only. [Reference dataset](https://huggingface.co/datasets/iamkaikai/PEOPLE-ILLUSTRATION-ART)

```sh
GPU_ID=0 python3 evaluation/clean_fid/evaluate.py --model ddpm_colage
```
