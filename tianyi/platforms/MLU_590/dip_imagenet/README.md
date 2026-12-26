# DiP ImageNet on MLU590

[DiP](https://github.com/NJU-PCALab/DiP) generates 256 × 256 ImageNet images from
class labels. The launcher downloads the EMA checkpoint from Hugging Face and
uses the author's PixelAE decoder, 100 Euler steps and guidance 1.0.

Build the shared image and generate three images from the repository root.
The first image uses seed 42, and the seed increases by one for each label.

```bash
docker build -t tianyi:mlu590-comfyui -f dockerfiles/Dockerfile_MLU590 dockerfiles/
bash tianyi/platforms/MLU_590/dip_imagenet/run.sh \
    --class-labels 0 10 20 --seed 42 --output-dir /outputs/dip_imagenet
```

The evaluation samples 100 classes and downloads the same ImageNet validation
references used by A100. The scorer writes FID and KID to
`outputs/dip_imagenet/imagenet_class_fid_mlu590/metrics.json`.

```bash
python3 evaluation/imagenet_class_fid/evaluate_MLU590.py --model dip_imagenet
```
