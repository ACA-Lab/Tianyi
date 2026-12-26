# google/ddpm-ema-celebahq-256 on Ascend 910B

Generate one image with the [Hugging Face checkpoint](https://huggingface.co/google/ddpm-ema-celebahq-256) and [A100 settings](../../../models/google_ddpm_ema_celebahq/config.json).

```bash
bash tianyi/platforms/Ascend_910B/google_ddpm_ema_celebahq/run.sh --seed 42 --output-dir /outputs/google_ddpm_ema_celebahq
```

Evaluate seeds 42–141 against [FFHQ statistics](https://www.cs.cmu.edu/~clean-fid/stats/ffhq_clean_trainval70k_256.npz) from 70,000 images with Clean-FID on CPU.

```bash
python3 -m evaluation.clean_fid.evaluate_ascend910b --model google_ddpm_ema_celebahq
```
