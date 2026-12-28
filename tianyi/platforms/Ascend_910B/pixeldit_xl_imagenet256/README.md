# PixelDiT-XL ImageNet 256 on Ascend 910B

The runner downloads [NVIDIA's epoch-320 checkpoint](https://huggingface.co/nvidia/PixelDiT-ImageNet) and uses the EMA weights for 100 Flow-DPM steps. See the [NVIDIA license](https://github.com/NVlabs/PixelDiT/blob/41f73006ae532b0b41fee72b181dc22891a5a01a/LICENSE) for noncommercial use terms.

```bash
bash tianyi/platforms/Ascend_910B/pixeldit_xl_imagenet256/run.sh --class-labels 207 --seed 42 --output-dir /outputs/pixeldit_xl
```

[Evaluate FID and KID](../../../../evaluation/imagenet_class_fid/) against 100 class-matched [ImageNet validation images](https://huggingface.co/datasets/benjamin-paine/imagenet-1k-256x256). ImageNet access terms apply.

```bash
python3 -m evaluation.imagenet_class_fid.evaluate_ascend910b --model pixeldit_xl_imagenet256
```
