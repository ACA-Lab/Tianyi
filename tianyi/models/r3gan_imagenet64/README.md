# R3GAN ImageNet 64×64

Generate 64 × 64 RGB images with the class-conditioned EMA generator. The A100 run used class 207 (golden retriever), a NumPy Gaussian latent per seed and the reference implementations of the resampling and activation operators. [Checkpoint](https://huggingface.co/brownvc/R3GAN-ImgNet-64x64/tree/5bda1786269503de606658a3881df487eaf4dd68) · [Author code and license](https://github.com/brownvc/R3GAN/tree/d36a0c8850a15f12b082f99e120826b3f4232143)

```sh
bash tianyi/models/r3gan_imagenet64/run.sh --seed 42 --class-index 207 --output-dir /outputs/r3gan_imagenet64
python3 evaluation/clean_fid/evaluate.py --model r3gan_imagenet64
```

The evaluation compared 100 generated images (seeds 42–141) with all 50 golden retriever images in the 64 × 64 ImageNet validation repack. Clean-FID FID was **131.2880522674251** and KID was **0.02851637025669648**. [Evaluation](../../../evaluation/clean_fid/README.md)
