# LightningDiT XL/1 on MetaX C500

[LightningDiT XL/1](https://huggingface.co/hustvl/lightningdit-xl-imagenet256-64ep) generates 256 × 256 images from ImageNet labels. The 64-epoch checkpoint uses a [VA-VAE decoder](https://huggingface.co/hustvl/vavae-imagenet256-f16d32-dinov2). Both platforms use the [same sampler](../../../models/lightningdit_xl_64ep/config.json) with 250 Euler steps, guidance 10 starting at 0.1 and a timestep shift of 0.3.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads the checkpoint, decoder and latent statistics from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/lightningdit_xl_64ep/run.sh \
  --label 207 --seed 42 --output-dir /outputs/lightningdit_xl_64ep
```

The [ImageNet evaluation](../../../../evaluation/imagenet1000/README.md) measures FID and KID using one generated image and one validation image for each of the 1,000 classes.

```sh
python3 -m evaluation.imagenet1000.evaluate_MUXIC500 --model lightningdit_xl_64ep
```
