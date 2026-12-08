# PixelDiT-XL ImageNet 256 on MetaX C500

PixelDiT-XL generates a 256 × 256 image from an ImageNet class label. The [epoch-320 EMA checkpoint](https://huggingface.co/nvidia/PixelDiT-ImageNet/tree/6584a95df021dd65e9e9257f671334c7bf1e4794) uses BF16 autocast, 100 Flow-DPM steps and CFG 2.75 over the guidance interval (0.1, 0.9), matching A100. The C500 launcher runs the denoiser in eager mode as in the C500 validation run.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/pixeldit_xl_imagenet256/run.sh \
  --class-labels 207 --seed 42 --output-dir /outputs/pixeldit_xl
```

The [ImageNet evaluation](../../../../evaluation/imagenet_class_fid/README.md) generates one image for each of 100 classes and measures Clean-FID and KID against the matching validation photographs.

```sh
python3 -m evaluation.imagenet_class_fid.evaluate_MUXIC500 --model pixeldit_xl_imagenet256
```
