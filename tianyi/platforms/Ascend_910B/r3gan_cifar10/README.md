# R3GAN CIFAR-10 on Ascend 910B

Generate an image with the [EMA checkpoint](https://huggingface.co/brownvc/R3GAN-CIFAR10/tree/38c153492d5a236fa797e018f1be7deca17bb246).

```bash
bash tianyi/platforms/Ascend_910B/r3gan_cifar10/run.sh --seed 42 --output-dir /outputs/r3gan_cifar10
```

Measure KID against 1,000 CIFAR-10 test images of airplanes.

```bash
python3 -m evaluation.cifar10_kid.evaluate_ascend910b --model r3gan_cifar10
```
