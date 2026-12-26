# Google DDPM Cat on MLU590

Google DDPM Cat generates 256×256 cat images from noise using an LSUN Cat checkpoint. Inference uses the same FP32 weights and 1,000-step DDPM schedule as A100. [Checkpoint](https://huggingface.co/google/ddpm-cat-256/tree/82ca0d5db4a5ec6ff0e9be8d86852490bc18a3d9)

```bash
bash tianyi/platforms/MLU_590/google_ddpm_cat/run.sh --seed 42 --count 1 --output-dir /outputs/google_ddpm_cat
```

```bash
python3 evaluation/clean_fid/evaluate_MLU590.py --model google_ddpm_cat
```

Clean-FID and KID compare 100 generated images with 300 [iNaturalist cat photos](../../../../evaluation/clean_fid/inaturalist_cats.csv). [Dataset and scoring](../../../../evaluation/clean_fid/README.md)
