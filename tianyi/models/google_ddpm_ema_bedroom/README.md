# google/ddpm-ema-bedroom-256

M000739 generates unconditional 256 × 256 images using a U-Net with its DDPM scheduler. Its A100 run used 1,000 inference steps, float32, one sample per call, and a CUDA random generator. [Frozen checkpoint](https://huggingface.co/google/ddpm-ema-bedroom-256/tree/df329a8d5319a212e813ba83427e4af56760c35f)

```bash
bash tianyi/models/google_ddpm_ema_bedroom/run.sh --seed 42 --count 1 --output-dir outputs/google_ddpm_ema_bedroom
python3 evaluation/clean_fid/evaluate.py --model google_ddpm_ema_bedroom
```

The archived distribution test compared seeds 42–141 with the 300 original JPEGs in the LSUN bedroom validation split. Clean-FID was **75.69138724660303**. Polynomial KID was **0.00473446898674244**. [Evaluation protocol](../../../evaluation/clean_fid/README.md)
