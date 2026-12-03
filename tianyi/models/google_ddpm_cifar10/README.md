# google/ddpm-cifar10-32

M000738 generates unconditional 32 × 32 images using a U-Net with its DDPM scheduler. Its A100 run used 1,000 inference steps, float32, one sample per call, and a CUDA random generator. [Frozen checkpoint](https://huggingface.co/google/ddpm-cifar10-32/tree/267b167dc01f0e4e61923ea244e8b988f84deb80)

```bash
bash tianyi/models/google_ddpm_cifar10/run.sh --seed 42 --count 1 --output-dir outputs/google_ddpm_cifar10
python3 evaluation/clean_fid/evaluate.py --model google_ddpm_cifar10
```

The archived distribution test compared seeds 42–141 with the original CIFAR-10 test batch (first 100 images per class; 1,000 images). Clean-FID was **158.203893460236**. Polynomial KID was **0.009754126558554298**. [Evaluation protocol](../../../evaluation/clean_fid/README.md)
