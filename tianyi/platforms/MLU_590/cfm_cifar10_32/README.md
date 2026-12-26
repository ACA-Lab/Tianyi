# CFM CIFAR-10 32 on MLU590

This flow-matching model generates unconditional 32 × 32 RGB images. The published FP32 U-Net runs for 1,000 steps with FlowMatchEulerDiscreteScheduler, using the same model configuration as A100. [Checkpoint](https://huggingface.co/FrankCCCCC/cfm-cifar10-32/tree/b3f30358497e11ce5011c00614c9b0521262f51c)

```bash
bash tianyi/platforms/MLU_590/cfm_cifar10_32/run.sh --seed 42 --count 1 --output-dir /outputs/cfm_cifar10_32
```

```bash
python3 evaluation/clean_fid/evaluate_MLU590.py --model cfm_cifar10_32
```

The evaluator compares 100 generated images with the first 100 test images in each CIFAR-10 class. It uses the original test batch and preserves the source image pixels. The corrected MLU590 run recorded FID 165.0293, compared with 163.7353 on A100. [Dataset and scoring](../../../../evaluation/clean_fid/README.md)
