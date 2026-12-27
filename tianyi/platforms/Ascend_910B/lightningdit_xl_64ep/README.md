# LightningDiT XL/1 64ep on Ascend 910B

The first run downloads [LightningDiT](https://huggingface.co/hustvl/lightningdit-xl-imagenet256-64ep) and [VA-VAE with latent statistics](https://huggingface.co/hustvl/vavae-imagenet256-f16d32-dinov2).

```bash
bash tianyi/platforms/Ascend_910B/lightningdit_xl_64ep/run.sh --label 207 --output-dir /outputs/sample
```

Evaluate one image per class against [ImageNet validation](https://huggingface.co/datasets/benjamin-paine/imagenet-1k-256x256) with FID and KID.

```bash
python -m evaluation.imagenet1000.evaluate_ascend910b --model lightningdit_xl_64ep
```
