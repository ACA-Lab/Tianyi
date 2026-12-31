# NCSN++ Church on Ascend 910B

Generate a 256 × 256 RGB image with the [Hugging Face checkpoint](https://huggingface.co/google/ncsnpp-church-256/tree/819e60b10ad98bfeac12931806cca04645aa5699) and 2,000 FP32 sampling steps. The runner rejects images with a pixel standard deviation of 1 or less.

```bash
bash tianyi/platforms/Ascend_910B/ncsnpp_church/run.sh --seed 42 --output-dir /outputs/ncsnpp_church
```

Score 100 images against 300 LSUN outdoor church validation images with Clean-FID and KID.

```bash
python3 -m evaluation.clean_fid.evaluate_ascend910b --model ncsnpp_church
```
