# ImageNet VA-VAE reconstruction

```bash
GPU_ID=0 python3 -m evaluation.imagenet_vavae.evaluate
```

The evaluation uses 100 held-out ILSVRC2012 validation images from
[ImageNet-1k 256×256](https://huggingface.co/datasets/benjamin-paine/imagenet-1k-256x256).
It selects one image from every tenth class to cover 100 distinct classes
with the original evaluation budget. Each reconstruction is scored against
its input for PSNR, SSIM and MAE. PyTorch FID 0.3.0 and full-set cubic KID
measure feature distances between the paired sets.

The recorded FID is 14.015226605075668. FID is sample-size sensitive and
the paired samples do not satisfy the independence assumption of the KID
U-statistic. The run uses one A100 for reconstruction and CPU for scoring.
