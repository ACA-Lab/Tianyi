# R3GAN ImageNet 32 on Ascend 910B

Generate an image with the [EMA checkpoint](https://huggingface.co/brownvc/R3GAN-ImgNet-32x32/tree/c45f51662d2456142dc609d6407c92cbbba18633).

```bash
bash tianyi/platforms/Ascend_910B/r3gan_imagenet32/run.sh --seed 42 --output-dir /outputs/r3gan_imagenet32
```

Compare class 207 with 50 golden retriever images from ImageNet validation using Clean-FID and KID.

```bash
python3 -m evaluation.clean_fid.evaluate_ascend910b --model r3gan_imagenet32
```
