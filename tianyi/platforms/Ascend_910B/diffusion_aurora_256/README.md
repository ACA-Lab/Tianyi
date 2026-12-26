# Diffusion Aurora 256 on Ascend 910B

Generate one image with the [Hugging Face checkpoint](https://huggingface.co/li-yan/diffusion-aurora-256) and [A100 settings](../../../models/diffusion_aurora_256/config.json).

```bash
bash tianyi/platforms/Ascend_910B/diffusion_aurora_256/run.sh --seed 42 --output-dir /outputs/diffusion_aurora_256
```

Evaluate seeds 42–141 against 110 [Wikimedia Commons aurora photos](../../../../evaluation/clean_fid/aurora_photos.csv) with Clean-FID on CPU.

```bash
python3 -m evaluation.clean_fid.evaluate_ascend910b --model diffusion_aurora_256
```
