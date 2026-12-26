# R3GAN ImageNet 64 on Ascend 910B

Generate an image with the [EMA checkpoint](https://huggingface.co/brownvc/R3GAN-ImgNet-64x64/tree/5bda1786269503de606658a3881df487eaf4dd68).

```bash
bash tianyi/platforms/Ascend_910B/r3gan_imagenet64/run.sh --seed 42 --output-dir /outputs/r3gan_imagenet64
```

Compare class 207 with 50 golden retriever images from ImageNet validation using Clean-FID and KID.

```bash
python3 -m evaluation.clean_fid.evaluate_ascend910b --model r3gan_imagenet64
```
