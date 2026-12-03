# google/ddpm-ema-cat-256

M000740 generates unconditional 256 × 256 cat images with the published float32 DDPM U-Net and scheduler, a CUDA generator and 1,000 steps per image. [Frozen checkpoint](https://huggingface.co/google/ddpm-ema-cat-256/tree/9517646c0efb301d44709f2e294f1548a6fdc408)

```bash
bash tianyi/models/google_ddpm_ema_cat/run.sh --seed 42 --count 1 --output-dir outputs/google_ddpm_ema_cat
python3 evaluation/clean_fid/evaluate.py --model google_ddpm_ema_cat
```

The archived A100 run generated one image for each seed from 42 to 141 and compared the outputs with 300 manually screened photographs of domestic cats on iNaturalist. Clean-FID was **212.06921799366023** and polynomial KID was **0.044332605606849776**. [Protocol and photographer credits](../../../evaluation/clean_fid/README.md)
