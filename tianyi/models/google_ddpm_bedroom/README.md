# google/ddpm-bedroom-256

M000734 generates unconditional 256 × 256 images using a U-Net with its DDPM scheduler. Its A100 run used 1,000 inference steps, float32, one sample per call, and a CUDA random generator. The historical source labels the original revision `28e2d65d2b28a00f4ac1d99703c7fc5a9d8b6dc3`. The public revision below provides identical U-Net, scheduler config and checkpoint bytes. [Frozen checkpoint](https://huggingface.co/google/ddpm-bedroom-256/tree/d6ccd889ac8a4c072ae35e63fed664718cdaa060)

```bash
bash tianyi/models/google_ddpm_bedroom/run.sh --seed 42 --count 1 --output-dir outputs/google_ddpm_bedroom
python3 evaluation/clean_fid/evaluate.py --model google_ddpm_bedroom
```

The archived distribution test compared seeds 42–141 with the 300 original JPEGs in the LSUN bedroom validation split. Clean-FID was **89.36486678358156**. Polynomial KID was **0.01226832266019568**. [Evaluation protocol](../../../evaluation/clean_fid/README.md)
