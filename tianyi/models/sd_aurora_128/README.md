# SD Aurora 128

Generate 128 × 128 aurora images with the published FP32 U-Net and DDPM scheduler. The original A100 inference used 1,000 steps and a CUDA generator for each seed. [Checkpoint](https://huggingface.co/alkiskoudounas/sd-aurora-128px/tree/c710dbfcf9a5d19d47dfef8eb1406a2e44f4ef61)

```sh
bash tianyi/models/sd_aurora_128/run.sh --seed 42 --output-dir /outputs/sd_aurora_128
python3 evaluation/clean_fid/evaluate.py --model sd_aurora_128
```

The 100 generated images scored **303.2454503184519 FID** and **0.3222314629695391 KID** against 110 ground-level aurora photos cropped to 128 × 128. [Evaluation](../../../evaluation/clean_fid/README.md) · [Photographer credits](../../../evaluation/clean_fid/aurora_photos.csv)
