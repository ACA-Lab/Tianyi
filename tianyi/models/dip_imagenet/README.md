# DiP ImageNet

Sample 256 × 256 class-conditioned images on one A100 with the author’s DiP EMA checkpoint and PixelAE decoder. Sampling uses 100 Euler steps with guidance 1.0. [Author code](https://github.com/NJU-PCALab/DiP) · [Weights](https://huggingface.co/zhen-nan/DiP)

```sh
GPU_ID=0 bash tianyi/models/dip_imagenet/run.sh --class-labels 0 10 20 --seed 42 --output-dir /outputs/dip_imagenet
```

The archived run used one sample for each label from 0 through 990 in steps of 10. Clean-FID FID was **189.01897814000324** and KID was **0.00651953488005044**. [Evaluation](../../../evaluation/imagenet_class_fid/README.md)

```sh
GPU_ID=0 python3 evaluation/imagenet_class_fid/evaluate.py --model dip_imagenet
```
