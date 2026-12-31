# DDPM MNIST on Ascend 910B

Sample one digit at a time with the [MNIST checkpoint](https://huggingface.co/1aurent/ddpm-mnist) and [25-step schedule](../../../models/ddpm_mnist/config.json).

```bash
bash tianyi/platforms/Ascend_910B/ddpm_mnist/run.sh --seed 42 --output-dir /outputs/ddpm_mnist
```

For KID, copy `classifier.pt` from the [A100 evaluation](../../../../evaluation/mnist_kid/) to `outputs/ddpm_mnist/kid100/`. The scorer checks the classifier weights and compares seeds 42–141 with the [MNIST test split](https://pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html).

```bash
python3 -m evaluation.mnist_kid.evaluate_ascend910b
```
