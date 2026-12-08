# DiP ImageNet on MetaX C500

DiP generates 256 × 256 images from ImageNet class labels. The C500 runner uses the same
EMA checkpoint and PixelAE decoder as A100, with FP32 model weights, seeded CPU noise,
100 Euler steps and guidance 1.0. [Author code](https://github.com/NJU-PCALab/DiP) ·
[Weights](https://huggingface.co/zhen-nan/DiP/tree/9c2ecc1e2b283cc6e16c79b7619cf6e683abb797)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node.
The first run downloads the checkpoint to the Hugging Face cache.

```sh
bash tianyi/platforms/MUXI_C500/dip_imagenet/run.sh \
  --class-labels 0 10 20 --seed 42 --output-dir /outputs/dip_imagenet
```

The evaluation generates one image for each of 100 fixed classes and scores the images
against the corresponding ImageNet validation samples. Using the same CPU scorer, FID
was **196.85** on C500 and **189.02** on A100.
[ImageNet evaluation](../../../../evaluation/imagenet_class_fid/README.md)

```sh
python3 -m evaluation.imagenet_class_fid.evaluate_MUXIC500 --model dip_imagenet
```
