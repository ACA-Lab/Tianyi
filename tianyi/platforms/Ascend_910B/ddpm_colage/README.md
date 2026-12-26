# Colage DDPM on Ascend 910B

Generate one image with the [Hugging Face checkpoint](https://huggingface.co/Dumoura/ddpm-celebahq-finetuned-colage-2epochs) and [A100 settings](../../../models/ddpm_colage/config.json).

```bash
bash tianyi/platforms/Ascend_910B/ddpm_colage/run.sh --seed 42 --output-dir /outputs/ddpm_colage
```

Evaluate seeds 42–141 against 333 [illustrations](https://huggingface.co/datasets/iamkaikai/PEOPLE-ILLUSTRATION-ART) with Clean-FID on CPU.

```bash
python3 -m evaluation.clean_fid.evaluate_ascend910b --model ddpm_colage
```
