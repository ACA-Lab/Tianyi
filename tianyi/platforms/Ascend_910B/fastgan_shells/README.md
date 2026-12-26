# FastGAN Shells on Ascend 910B

Generate a 1024 × 1024 image with the [HugGAN checkpoint](https://huggingface.co/huggan/fastgan-few-shot-shells/tree/698843e8a0c88fb7384898ca5f09f82b55b26a93).

```bash
bash tianyi/platforms/Ascend_910B/fastgan_shells/run.sh --seed 42 --output-dir /outputs/fastgan_shells
```

Measure full-sample KID against 12 iNaturalist seashell photos.

```bash
python3 -m evaluation.seashell_kid.evaluate_ascend910b
```
