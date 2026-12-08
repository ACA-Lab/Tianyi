# RiT-XL/16 on MLU590

[RiT-XL/16](https://huggingface.co/le723z/RiT) generates 256 × 256 ImageNet images
from class labels. The denoiser and DINOv2-Small representation decoder weights
download from Hugging Face. The sampler uses FP32, 25 Heun steps, and guidance
3.7 with the same schedule as A100.

Build the shared image from the repository root and generate one sample per
requested label. The example writes three images to `outputs/rit_xl`.

```bash
docker build -t tianyi:mlu590-comfyui -f dockerfiles/Dockerfile_MLU590 dockerfiles/
bash tianyi/platforms/MLU_590/rit_xl/run.sh \
    --class-labels 0 10 20 --seed 42 --output-dir /outputs/rit_xl
```

The evaluation generates one sample for each of the 100 frozen classes. It
downloads the same ImageNet references as A100 and writes FID and KID to
`outputs/rit_xl/imagenet_class_fid_mlu590/metrics.json`.

```bash
python3 evaluation/imagenet_class_fid/evaluate_MLU590.py --model rit_xl
```
