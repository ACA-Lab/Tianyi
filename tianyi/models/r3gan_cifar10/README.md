# R3GAN CIFAR-10

Generate 32 × 32 RGB images with the class-conditioned EMA generator. The A100 run used class 0 (airplane), a NumPy Gaussian latent per seed and the reference implementations of the resampling and activation operators. [Checkpoint](https://huggingface.co/brownvc/R3GAN-CIFAR10/tree/38c153492d5a236fa797e018f1be7deca17bb246) · [Author code and license](https://github.com/brownvc/R3GAN/tree/d36a0c8850a15f12b082f99e120826b3f4232143)

```sh
bash tianyi/models/r3gan_cifar10/run.sh --seed 42 --class-index 0 --output-dir /outputs/r3gan_cifar10
python3 evaluation/cifar10_kid/evaluate.py --model r3gan_cifar10
```

The evaluation compared 100 generated images (seeds 42–141) with 1,000 airplane images in the CIFAR-10 test split. Clean-FID KID was **0.00045970010653409194** and FID was **132.5903046388596**. [Evaluation](../../../evaluation/cifar10_kid/README.md)
