# google/ddpm-cat-256

M000735 generates unconditional 256 × 256 cat images with the published float32 DDPM U-Net and scheduler, a CUDA generator and 1,000 steps per image. [Frozen checkpoint](https://huggingface.co/google/ddpm-cat-256/tree/82ca0d5db4a5ec6ff0e9be8d86852490bc18a3d9)

```bash
bash tianyi/models/google_ddpm_cat/run.sh --seed 42 --count 1 --output-dir outputs/google_ddpm_cat
python3 evaluation/clean_fid/evaluate.py --model google_ddpm_cat
```

The archived A100 run generated one image for each seed from 42 to 141 and compared the outputs with 300 manually screened photographs of domestic cats on iNaturalist. Clean-FID was **216.53053151535164** and polynomial KID was **0.03927550071022726**. [Protocol and photographer credits](../../../evaluation/clean_fid/README.md)
