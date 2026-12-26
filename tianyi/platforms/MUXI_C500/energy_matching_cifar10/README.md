# Energy Matching CIFAR-10 on MetaX C500

Energy Matching generates 32 × 32 CIFAR-10 images without a class label.
The runner uses the author's EMA checkpoint and FP32 Heun sampler with step
size 0.01 through time 3.25. Each sample's seed controls both its initial
noise and its Brownian path. [Author implementation](https://github.com/m1balcerak/EnergyMatching/tree/4fb994498d379324b4bfe67ee353105f0d1e3541) ·
[EMA checkpoint](https://huggingface.co/m1balcerak/energy_matching/tree/7399a10213070330a9a93da51cbc4b9933dda50b)

```sh
bash tianyi/platforms/MUXI_C500/energy_matching_cifar10/run.sh \
  --seed 42 --output-dir /outputs/energy_matching_cifar10
```

The [CIFAR-10 evaluator](../../../../evaluation/cifar10_distribution/)
compares 10,000 generated images with the official test batch. The accepted
FID was 7.7035 on C500 and 7.7062 on A100.

```sh
python3 -m evaluation.cifar10_distribution.evaluate_MUXIC500
```
