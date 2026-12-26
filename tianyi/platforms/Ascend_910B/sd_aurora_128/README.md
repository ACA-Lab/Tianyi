# SD Aurora 128 on Ascend 910B

Generate one image with the [Hugging Face checkpoint](https://huggingface.co/alkiskoudounas/sd-aurora-128px) and [A100 settings](../../../models/sd_aurora_128/config.json).

```bash
bash tianyi/platforms/Ascend_910B/sd_aurora_128/run.sh --seed 42 --output-dir /outputs/sd_aurora_128
```

Evaluate seeds 42–141 against 110 [Wikimedia Commons aurora photos](../../../../evaluation/clean_fid/aurora_photos.csv) with Clean-FID on CPU.

```bash
python3 -m evaluation.clean_fid.evaluate_ascend910b --model sd_aurora_128
```
