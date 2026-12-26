# ImageNet VA-VAE reconstruction

```bash
GPU_ID=0 python3 -m evaluation.imagenet_vavae.evaluate
```

For MetaX C500, set `MUXI_RENDER_DEVICE` to the allocated render node and run:

```bash
python3 -m evaluation.imagenet_vavae.evaluate_MUXIC500
```

The evaluation uses 100 held-out ILSVRC2012 validation images from
[ImageNet-1k 256×256](https://huggingface.co/datasets/benjamin-paine/imagenet-1k-256x256).
It selects one image from every tenth class to cover 100 distinct classes
with the original evaluation budget. Each reconstruction is scored against
its input for PSNR, SSIM and MAE. PyTorch FID 0.3.0 and full-set cubic KID
measure feature distances between the paired sets.

The recorded FID is 14.015226605075668. FID is sample-size sensitive and
the paired samples do not satisfy the independence assumption of the KID
U-statistic. Each platform uses one accelerator for reconstruction and scoring.
The recorded C500 FID on the same 100 images is 14.035481156408537.

## MLU590

[Build the MLU590 image](../../dockerfiles/README.md#mlu590-images) and run the [model example](../../tianyi/platforms/MLU_590/vavae_imagenet256/README.md) from the repository root.

```bash
python3 evaluation/imagenet_vavae/evaluate_MLU590.py --model vavae_imagenet256
```
