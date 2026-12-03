# CIFAR-10 test distribution

```bash
python -m evaluation.cifar10_distribution.evaluate --gpus 0,1,2,3
```

Four A100s generate 2,500 samples each, using seeds 42–10,041 across the
four shards. The scorer compares all 10,000 outputs with all 10,000 images
in the official CIFAR-10 test batch using canonical PyTorch FID Inception
pool3 features. KID uses 100 subsets of 1,000 images with seed 42.
[Official dataset](https://cave.cs.toronto.edu/kriz/cifar.html)
