# R3GAN ImageNet 32×32 on MLU590

R3GAN generates 32×32 RGB images with a class-conditioned EMA generator. Both platforms use the same FP32 checkpoint and NumPy latent seeds. [Checkpoint](https://huggingface.co/brownvc/R3GAN-ImgNet-32x32/tree/c45f51662d2456142dc609d6407c92cbbba18633)

```bash
bash tianyi/platforms/MLU_590/r3gan_imagenet32/run.sh --seed 42 --class-index 207 --output-dir /outputs/r3gan_imagenet32
```

```bash
python3 evaluation/clean_fid/evaluate_MLU590.py --model r3gan_imagenet32
```

Clean-FID and KID use 100 generated images of class 207 (golden retriever) and the 50 matching ImageNet validation images. [ImageNet validation](https://huggingface.co/datasets/benjamin-paine/imagenet-1k-32x32/tree/1932ab041d31b7853f4b00033635c9220be5f622)
