# PixelDiT-XL ImageNet 256

The epoch-320 checkpoint generates 256 × 256 images from ImageNet class IDs. Its EMA denoiser uses 100 Flow-DPM steps, BF16 autocast and CFG 2.75 on the interval (0.1, 0.9). [NVIDIA checkpoint](https://huggingface.co/nvidia/PixelDiT-ImageNet/tree/6584a95df021dd65e9e9257f671334c7bf1e4794) · [PixelDiT sampling configuration](https://github.com/NVlabs/PixelDiT/blob/41f73006ae532b0b41fee72b181dc22891a5a01a/c2i/configs/pix256_xl.yaml)

```sh
bash tianyi/models/pixeldit_xl_imagenet256/run.sh --class-labels 207 --seed 42 --output-dir /outputs/pixeldit_xl
python3 evaluation/imagenet_class_fid/evaluate.py --model pixeldit_xl_imagenet256
```

The recorded single-A100 run scored **171.516350** FID and **0.00439970** KID against 100 class-matched ImageNet validation images. [Evaluation](../../../evaluation/imagenet_class_fid/README.md)
