# R3GAN CIFAR-10 on MLU590

R3GAN is a class-conditional GAN that generates 32 × 32 RGB images. Both launchers use the publisher's EMA generator and CPU NumPy seeds. The MLU590 port casts each latent to the first generator stage's dtype before transferring it to the card. [Checkpoint](https://huggingface.co/brownvc/R3GAN-CIFAR10/tree/38c153492d5a236fa797e018f1be7deca17bb246)

## Inference

Run from the repository root with the shared MLU590 image. The launcher downloads the pinned checkpoint from Hugging Face.

```sh
bash tianyi/platforms/MLU_590/r3gan_cifar10/run.sh \
  --seed 42 --class-index 0 --output-dir /outputs/r3gan_cifar10
```

## Evaluation

Clean-FID 0.1.35 scores 100 generated airplanes against all 1,000 airplane images in the official CIFAR-10 test split. The archived MLU590 run scored a KID of **0.0004478212**. [Evaluation protocol](../../../../evaluation/cifar10_kid/README.md)

```sh
python3 evaluation/cifar10_kid/evaluate_MLU590.py --model r3gan_cifar10
```
