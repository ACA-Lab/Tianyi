# SiT-ReDi XL/2 on MLU590

SiT-ReDi XL/2 generates a 256 × 256 image from an ImageNet label. The launcher
downloads the pinned ReDi source, EMA checkpoint, and SD VAE. The sampler uses
30 Euler SDE steps, sigma diffusion, and CFG 2.4. The VAE decodes the first four
channels of the final latent. [Weights](https://huggingface.co/zelaki/SiT-ReDi-XL-2/tree/da108b5edb820ef0eed653770b381e0582004b82)

Use the shared MLU590 image to generate a sample for class 207.

```bash
docker build -t tianyi:mlu590-comfyui -f dockerfiles/Dockerfile_MLU590 dockerfiles/
bash tianyi/platforms/MLU_590/sit_redi_xl2/run.sh \
    --class-labels 207 --seed 42 --output-dir /outputs/sit_redi_xl2
```

Evaluation generates one sample for each of the same 100 classes as A100 and
scores FID and KID using the pinned public ImageNet references.

```bash
python3 evaluation/imagenet_class_fid/evaluate_MLU590.py --model sit_redi_xl2
```
