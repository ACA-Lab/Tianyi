# FastGAN Universe on Ascend 910B

Generate a 1024 × 1024 image with the [HugGAN checkpoint](https://huggingface.co/huggan/fastgan-few-shot-universe/tree/803e4d48ccece45a699d04bed973fdca992e3e40).

```bash
bash tianyi/platforms/Ascend_910B/fastgan_universe/run.sh --seed 42 --output-dir /outputs/fastgan_universe
```

Measure KID against 45 NASA images using 100 subsets of 30 images.

```bash
python3 -m evaluation.nasa_universe.evaluate_ascend910b --model fastgan_universe
```
