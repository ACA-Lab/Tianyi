# diffusers/ddpm-cifar10-32-demo

M000501 generates unconditional 32 × 32 images using a U-Net with its DDPM scheduler. Its A100 run used 1,000 inference steps, float32, one sample per call, and a CUDA random generator. [Frozen checkpoint](https://huggingface.co/diffusers/ddpm-cifar10-32-demo/tree/e3add206d764db104c341b30a8ea37ee957faf99)

```bash
bash tianyi/models/ddpm_cifar10_demo/run.sh --seed 42 --count 1 --output-dir outputs/ddpm_cifar10_demo
python3 evaluation/clean_fid/evaluate.py --model ddpm_cifar10_demo
```

The archived distribution test compared seeds 42–141 with the original CIFAR-10 test batch (first 100 images per class; 1,000 images). Clean-FID was **158.203893460236**. Polynomial KID was **0.009754126558554298**. [Evaluation protocol](../../../evaluation/clean_fid/README.md)
