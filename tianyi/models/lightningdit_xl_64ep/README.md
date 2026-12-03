# LightningDiT XL/1 ImageNet 64 epochs

```bash
bash tianyi/models/lightningdit_xl_64ep/run.sh --label 207 --output-dir /outputs/lightningdit_xl_64ep
```

The class-conditioned checkpoint generates 256 × 256 images with the
publisher's VA-VAE decoder, 250 Euler steps and guidance scale 10.
[Author code](https://github.com/hustvl/LightningDiT/tree/f315f25b6aaad600b4d8e50a8167ce06f2e957f3)
[Checkpoint](https://huggingface.co/hustvl/lightningdit-xl-imagenet256-64ep/tree/d930ceaee78a55a8b2c66f38eec0fdb8097c41cc)
