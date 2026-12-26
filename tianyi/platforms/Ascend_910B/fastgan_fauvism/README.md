# FastGAN Fauvism on Ascend 910B

Generate a 1024 × 1024 image with the [HugGAN checkpoint](https://huggingface.co/huggan/fastgan-few-shot-fauvism-still-life/tree/502ee8340517914274b3defaf5dfe3a29240c71f).

```bash
bash tianyi/platforms/Ascend_910B/fastgan_fauvism/run.sh --seed 42 --output-dir /outputs/fastgan_fauvism
```

Measure KID against 11 Fauvist still lifes with 2,000 bootstrap resamples.

```bash
python3 -m evaluation.fauvism_kid.evaluate_ascend910b
```
