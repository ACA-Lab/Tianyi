# google/ddpm-ema-celebahq-256 on Ascend 910B

Sample with the [Hugging Face checkpoint](https://huggingface.co/google/ddpm-ema-celebahq-256) in 1,000 steps per image.

```bash
bash tianyi/platforms/Ascend_910B/google_ddpm_ema_celebahq/run.sh --seed 42 --output-dir /outputs/google_ddpm_ema_celebahq
```

Evaluate seeds 42–141 against [FFHQ statistics](https://www.cs.cmu.edu/~clean-fid/stats/ffhq_clean_trainval70k_256.npz) from 70,000 images with Clean-FID. Extract features on the NPU in batches of 16.

```bash
python3 -m evaluation.clean_fid.evaluate_ascend910b --model google_ddpm_ema_celebahq
```
