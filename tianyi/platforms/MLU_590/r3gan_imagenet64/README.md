# R3GAN ImageNet 64×64 on MLU590

R3GAN generates 64×64 RGB images with a class-conditioned EMA generator. Both platforms use the same FP32 checkpoint and NumPy latent seeds. [Checkpoint](https://huggingface.co/brownvc/R3GAN-ImgNet-64x64/tree/5bda1786269503de606658a3881df487eaf4dd68)

```bash
bash tianyi/platforms/MLU_590/r3gan_imagenet64/run.sh --seed 42 --class-index 207 --output-dir /outputs/r3gan_imagenet64
```

```bash
python3 evaluation/clean_fid/evaluate_MLU590.py --model r3gan_imagenet64
```

Clean-FID and KID use 100 generated images of class 207 (golden retriever) and the 50 matching ImageNet validation images. [ImageNet validation](https://huggingface.co/datasets/benjamin-paine/imagenet-1k-64x64/tree/f12246fedf1127d5b34bea760b61ef00e0f3d603)
