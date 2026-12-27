# Energy Matching CIFAR-10 on Ascend 910B

Generate a 32 × 32 image with the [CIFAR-10 checkpoint](https://huggingface.co/m1balcerak/energy_matching).

```bash
bash tianyi/platforms/Ascend_910B/energy_matching_cifar10/run.sh --output-dir /outputs/cifar10
```

The evaluator runs four groups of 2,500 samples on one NPU and computes FID and KID against the [CIFAR-10 test set](https://www.cs.toronto.edu/~kriz/cifar.html).

```bash
python3 -m evaluation.cifar10_distribution.evaluate_ascend910b
```
