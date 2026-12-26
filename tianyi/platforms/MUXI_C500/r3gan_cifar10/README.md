# R3GAN CIFAR-10 on MetaX C500

[R3GAN](https://github.com/brownvc/R3GAN) generates 32 × 32 RGB images
conditioned on a CIFAR-10 class. The runner downloads the
[EMA checkpoint](https://huggingface.co/brownvc/R3GAN-CIFAR10)
and uses the same class labels, latent vectors and EMA generator as the
A100 runner. The first block runs on the CPU. The remaining blocks use
BF16 convolutions with the A100 accumulation order.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
on a host with AVX-512F and AVX-512DQ. Set `MUXI_RENDER_DEVICE` to the
assigned render node. Class 0 generates
airplanes. Each seed selects one Gaussian latent with NumPy.

```sh
bash tianyi/platforms/MUXI_C500/r3gan_cifar10/run.sh \
  --seed 42 --class-index 0 --output-dir /outputs/r3gan_cifar10
```

## Evaluation

The [CIFAR-10 KID evaluation](../../../../evaluation/cifar10_kid/README.md)
generates 100 images with seeds 42–141 and compares them with the 1,000
airplanes in the [CIFAR-10 test split](https://www.cs.toronto.edu/~kriz/cifar.html).
Clean-FID reports KID and FID in `metrics.json`.

```sh
python3 -m evaluation.cifar10_kid.evaluate_MUXIC500 --model r3gan_cifar10
```
