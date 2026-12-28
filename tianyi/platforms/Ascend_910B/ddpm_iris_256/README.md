# DDPM Iris 256 on Ascend 910B

Generate one image with the [Hugging Face checkpoint](https://huggingface.co/nakajimayoshi/ddpm-iris-256) and [A100 settings](../../../models/ddpm_iris_256/config.json).

```bash
bash tianyi/platforms/Ascend_910B/ddpm_iris_256/run.sh --seed 42 --output-dir /outputs/ddpm_iris_256
```

Evaluate seeds 42–141 against 100 fields from [IDR0160 screenA](https://ftp.ebi.ac.uk/pub/databases/IDR/idr0160-lippincott-pyroptosis/) with Clean-FID on CPU.

```bash
python3 -m evaluation.idr0160.evaluate_ascend910b
```
