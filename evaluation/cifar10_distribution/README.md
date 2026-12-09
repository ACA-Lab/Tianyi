# CIFAR-10 test distribution

```bash
python -m evaluation.cifar10_distribution.evaluate --gpus 0,1,2,3
```

Four A100s generate 2,500 samples each, using seeds 42–10,041 across the
four shards. The scorer compares all 10,000 outputs with all 10,000 images
in the official CIFAR-10 test batch using canonical PyTorch FID Inception
pool3 features. KID uses 100 subsets of 1,000 images with seed 42.
[Official dataset](https://cave.cs.toronto.edu/kriz/cifar.html)

## MetaX C500

Run the same 10,000 seeds on one C500. The evaluator generates the shards in
sequence and computes FID and KID on CPU against the official test batch.

```sh
python3 -m evaluation.cifar10_distribution.evaluate_MUXIC500
```

Use `--score-only --output-dir /path/to/run` to score an existing `generated/`
directory containing all 10,000 PNGs.
