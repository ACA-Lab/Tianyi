# ArtGAN on MetaX C500

ArtGAN generates 64 × 64 paintings from random latent vectors. The launcher downloads the original HugGAN checkpoint. C500 uses the shared PyTorch inference code, with the same CPU seed sequence and batches of up to 128 images as A100. [Checkpoint](https://huggingface.co/huggan/ArtGAN/tree/6fdbe9b277300fee0b593cdfb1f68a7b8ca6d627)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/artgan/run.sh \
  --seed 42 --output-dir /outputs/artgan
```

The [NGA ArtGAN evaluation](../../../../evaluation/nga_artgan/README.md) compares 10,000 generations with 2,911 paintings using KID and FID from Inception pool3 features.

```sh
python3 -m evaluation.nga_artgan.evaluate_MUXIC500
```
