# Energy Matching CIFAR-10

```bash
bash tianyi/models/energy_matching_cifar10/run.sh --output-dir /outputs/energy_matching_cifar10
```

The generator uses the author's EMA checkpoint and Heun SDE sampler. Initial
noise and the Brownian path each use the seed for the sample's global
position.
[Author implementation](https://github.com/m1balcerak/EnergyMatching/tree/4fb994498d379324b4bfe67ee353105f0d1e3541)
[Checkpoint](https://huggingface.co/m1balcerak/energy_matching/tree/7399a10213070330a9a93da51cbc4b9933dda50b)
