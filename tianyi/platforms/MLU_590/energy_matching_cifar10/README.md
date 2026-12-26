# Energy Matching CIFAR-10 on MLU590

[Energy Matching](https://huggingface.co/m1balcerak/energy_matching/tree/7399a10213070330a9a93da51cbc4b9933dda50b) generates 32 × 32 RGB images without a text prompt. It uses the [author’s](https://github.com/m1balcerak/EnergyMatching/tree/4fb994498d379324b4bfe67ee353105f0d1e3541) EMA checkpoint and Heun sampler.

## Inference

This single-card example writes `outputs/cifar10/00000000.png`. Each sample uses the same seed for its initial noise and Brownian path.

```bash
tianyi/platforms/MLU_590/energy_matching_cifar10/run.sh \
    --seed 42 --count 1 --output-dir /outputs/cifar10
```

## Evaluation

The [CIFAR-10 evaluation](../../../../evaluation/cifar10_distribution/README.md) generates 2,500 images on each of four cards and computes FID and KID against all 10,000 test images. It uses cards 0–3 by default. To select another set, append `--cards 4,5,6,7`.

```bash
python3 evaluation/cifar10_distribution/evaluate_MLU590.py --model energy_matching_cifar10
```

FID was 7.7472 on MLU590 and 7.7062 on A100. Lower is better.
