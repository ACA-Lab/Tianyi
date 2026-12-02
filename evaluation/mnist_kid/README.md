# MNIST feature KID

```bash
python3 evaluation/mnist_kid/evaluate.py
```

This evaluation measures how closely the unconditional DDPM's 100 generated digits match the official MNIST test split. The command runs one A100, generates seeds 42–141, and writes the images and scores to `outputs/ddpm_mnist/kid100/`.

The scorer trains the archived feature-network architecture on the 60,000 MNIST training images. It uses two convolutional layers (32 and 64 channels), a 128-unit feature layer, and a ten-class head. Training uses seed 20261106, five epochs, batches of 128 and Adam with a learning rate of 0.001. Test labels are used only to report held-out classification accuracy. Torchvision downloads the official images and labels. [MNIST dataset implementation](https://github.com/pytorch/vision/blob/v0.21.0/torchvision/datasets/mnist.py)

The score uses the 128-dimensional features after ReLU and the unbiased squared maximum mean discrepancy with a cubic kernel. It reports the mean over 20 seeded subsets of 1,000 test images sampled without replacement. The 95% interval resamples the fixed generated images and the first reference subset 500 times. This exploratory digit-specific metric is reported in its original units. Lower values indicate closer feature distributions.

The archived mean was **62.8594336770474**, with SD **8.17307973** across reference subsets. The classifier correctly predicted 9,889 of 10,000 test digits. The run saves `metrics.json`, features, reference indices, the 20 estimates and bootstrap estimates. Use `--smoke` to exercise the same scoring path on two generated digits, the minimum for the off-diagonal kernel estimate.
