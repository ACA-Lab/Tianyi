# R3GAN ImageNet 32×32

Generate 32 × 32 RGB images with the class-conditioned EMA generator. The A100 run used class 207 (golden retriever), a NumPy Gaussian latent per seed and the reference implementations of the resampling and activation operators. [Checkpoint](https://huggingface.co/brownvc/R3GAN-ImgNet-32x32/tree/c45f51662d2456142dc609d6407c92cbbba18633) · [Author code and license](https://github.com/brownvc/R3GAN/tree/d36a0c8850a15f12b082f99e120826b3f4232143)

```sh
bash tianyi/models/r3gan_imagenet32/run.sh --seed 42 --class-index 207 --output-dir /outputs/r3gan_imagenet32
python3 evaluation/clean_fid/evaluate.py --model r3gan_imagenet32
```

The evaluation compared 100 generated images (seeds 42–141) with all 50 golden retriever images in the 32 × 32 ImageNet validation repack. Clean-FID FID was **198.3851875508712** and KID was **0.06026840246332913**. [Evaluation](../../../evaluation/clean_fid/README.md)
