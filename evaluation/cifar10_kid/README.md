# CIFAR-10 Inception KID

```sh
python3 evaluation/cifar10_kid/evaluate.py --model ddpm_ema_cifar10
```

For EMA DDPM on C500, build the shared image and set `MUXI_RENDER_DEVICE` to the allocated render node. [C500 image](../../dockerfiles/Dockerfile_MUXIC500)

```sh
python3 -m evaluation.cifar10_kid.evaluate_MUXIC500
```

Generate 100 images with seeds 42–141 and compare them with CIFAR-10 test images in official index order. DDPM EMA uses all 10,000 images. The class-conditioned R3GAN run uses all 1,000 images labeled airplane. Clean-FID 0.1.35 extracts 2,048-dimensional Inception features on one accelerator, with 32 images per batch. [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) · [Clean-FID](https://github.com/GaParmar/clean-fid)

The primary metric is degree-three polynomial KID. The evaluation averages 100 subsets of 100 images using NumPy seed 42, drawing reference indices first. It saves both feature arrays, the subset indices and scores, and the FID computed over both complete feature sets.

## R3GAN CIFAR-10 on MetaX C500

The [R3GAN runner](../../tianyi/platforms/MUXI_C500/r3gan_cifar10/README.md)
generates 100 airplanes with class index 0 and seeds 42–141. The scorer
compares them with all 1,000 airplanes in the CIFAR-10 test split.

```sh
python3 -m evaluation.cifar10_kid.evaluate_MUXIC500 --model r3gan_cifar10
```

To score the same images again, add `--score-only`. The default output
directory is `outputs/r3gan_cifar10/cifar10_kid_muxic500`.

With the same 100 KID subsets and GPU feature extraction, R3GAN scored
**0.0004597001** on A100 and **0.0004569529** on C500.
