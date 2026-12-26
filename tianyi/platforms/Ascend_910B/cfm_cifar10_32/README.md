# FrankCCCCC/cfm-cifar10-32 on Ascend 910B

Generate one image with the [Hugging Face checkpoint](https://huggingface.co/FrankCCCCC/cfm-cifar10-32) and [A100 settings](../../../models/cfm_cifar10_32/config.json).

```bash
bash tianyi/platforms/Ascend_910B/cfm_cifar10_32/run.sh --seed 42 --output-dir /outputs/cfm_cifar10_32
```

Evaluate seeds 42–141 against the first 100 test images per class from [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) with Clean-FID on CPU.

```bash
python3 -m evaluation.clean_fid.evaluate_ascend910b --model cfm_cifar10_32
```
