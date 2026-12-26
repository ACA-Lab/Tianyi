# PixelDiT-XL ImageNet 256 on MLU590

PixelDiT-XL generates 256 × 256 images from ImageNet labels. The epoch-320
checkpoint uses BF16 autocast with FP32 EMA weights, 100 Flow-DPM steps and CFG
2.75 over the interval 0.1–0.9. The entry point downloads the pinned checkpoint
from Hugging Face. [NVIDIA sampling parameters](https://github.com/NVlabs/PixelDiT/blob/41f73006ae532b0b41fee72b181dc22891a5a01a/c2i/README.md)

Build the shared MLU590 image and generate a sample for class 207.

```bash
docker build -t tianyi:mlu590-comfyui -f dockerfiles/Dockerfile_MLU590 dockerfiles/
bash tianyi/platforms/MLU_590/pixeldit_xl_imagenet256/run.sh \
    --class-labels 207 --seed 42 --output-dir /outputs/pixeldit_xl
```

Evaluation generates 100 classes and scores FID and KID using the same public
ImageNet validation references as A100.

```bash
python3 evaluation/imagenet_class_fid/evaluate_MLU590.py --model pixeldit_xl_imagenet256
```
