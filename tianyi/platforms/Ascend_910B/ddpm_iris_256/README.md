# DDPM Iris 256 on Ascend 910B

Generate one 256 × 256 microscopy image at a time with [DDPM Iris](https://huggingface.co/nakajimayoshi/ddpm-iris-256) and 1,000 FP32 sampling steps.

```bash
bash tianyi/platforms/Ascend_910B/ddpm_iris_256/run.sh --seed 42 --output-dir /outputs/ddpm_iris_256
```

Compute Clean-FID and KID on CPU for seeds 42–141 against 100 fields from [IDR0160 screenA](https://ftp.ebi.ac.uk/pub/databases/IDR/idr0160-lippincott-pyroptosis/).

```bash
python3 -m evaluation.idr0160.evaluate_ascend910b
```
