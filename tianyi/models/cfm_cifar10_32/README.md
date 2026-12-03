# FrankCCCCC/cfm-cifar10-32

M000691 generates unconditional 32 × 32 images using a flow-matching U-Net with FlowMatchEulerDiscreteScheduler. Its A100 run used 1,000 inference steps, float32, one sample per call, and a CUDA random generator. [Frozen checkpoint](https://huggingface.co/FrankCCCCC/cfm-cifar10-32/tree/b3f30358497e11ce5011c00614c9b0521262f51c)

```bash
bash tianyi/models/cfm_cifar10_32/run.sh --seed 42 --count 1 --output-dir outputs/cfm_cifar10_32
python3 evaluation/clean_fid/evaluate.py --model cfm_cifar10_32
```

The archived distribution test compared seeds 42–141 with the original CIFAR-10 test batch (first 100 images per class; 1,000 images). Clean-FID was **163.73532366429407**. Polynomial KID was **0.014810480291193182**. [Evaluation protocol](../../../evaluation/clean_fid/README.md)
