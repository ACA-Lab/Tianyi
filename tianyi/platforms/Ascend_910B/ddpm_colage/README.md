# Colage DDPM on Ascend 910B

Generate one 256 × 256 image at a time with the [Colage checkpoint](https://huggingface.co/Dumoura/ddpm-celebahq-finetuned-colage-2epochs) and [1,000 FP32 steps](../../../models/ddpm_colage/config.json).

```bash
bash tianyi/platforms/Ascend_910B/ddpm_colage/run.sh --seed 42 --output-dir /outputs/ddpm_colage
```

Compute Clean-FID and KID on CPU for seeds 42–141 against 333 [illustrations](https://huggingface.co/datasets/iamkaikai/PEOPLE-ILLUSTRATION-ART).

```bash
python3 -m evaluation.clean_fid.evaluate_ascend910b --model ddpm_colage
```
