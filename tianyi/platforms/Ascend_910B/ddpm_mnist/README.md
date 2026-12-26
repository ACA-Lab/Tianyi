# DDPM MNIST on Ascend 910B

Generate one image with the [Hugging Face checkpoint](https://huggingface.co/1aurent/ddpm-mnist) and [A100 settings](../../../models/ddpm_mnist/config.json).

```bash
bash tianyi/platforms/Ascend_910B/ddpm_mnist/run.sh --seed 42 --output-dir /outputs/ddpm_mnist
```

Compute KID for 100 digits. The evaluator downloads [MNIST](https://pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html) and trains the feature classifier for five epochs on the NPU.

```bash
python3 -m evaluation.mnist_kid.evaluate_ascend910b
```
