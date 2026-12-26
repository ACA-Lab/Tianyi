# LightningDiT XL/1 ImageNet 64 epochs on MLU590

LightningDiT XL/1 generates 256 × 256 images from ImageNet class IDs. It uses
the 64-epoch checkpoint and the VA-VAE decoder from Hugging Face, with 250 Euler
steps and guidance scale 10. The MLU590 uses the same four-image evaluation
batch as A100. [Author code](https://github.com/hustvl/LightningDiT/tree/f315f25b6aaad600b4d8e50a8167ce06f2e957f3)

Build the shared image and generate one image for class 207.

```bash
docker build -t tianyi:mlu590-comfyui -f dockerfiles/Dockerfile_MLU590 dockerfiles/
bash tianyi/platforms/MLU_590/lightningdit_xl_64ep/run.sh \
    --label 207 --output-dir /outputs/lightningdit_xl_64ep
```

Evaluation generates one image per ImageNet class, downloads the 1,000 pinned
references, and writes FID and KID to
`outputs/lightningdit_xl_64ep/imagenet1000_mlu590/metrics.json`.

```bash
python3 evaluation/imagenet1000/evaluate_MLU590.py --model lightningdit_xl_64ep
```
