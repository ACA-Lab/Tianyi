# FACM stage 2, 100 epochs on MLU590

FACM generates 256 × 256 images from ImageNet class IDs in two consistency
steps. It uses the 100-epoch EMA weights and the VA-VAE decoder with the released
latent statistics. The sampler uses FP32 weights, CFG 1 and a guidance lower
bound of 0.125. [Model weights](https://huggingface.co/Peterande/FACM/tree/b7b5fee6d3f43347883d0fe6f9f357e3068375b8)

Build the shared image and generate a sample for ImageNet class 207.

```bash
docker build -t tianyi:mlu590-comfyui -f dockerfiles/Dockerfile_MLU590 dockerfiles/
bash tianyi/platforms/MLU_590/facm_stage2/run.sh \
    --class-labels 207 --seed 42 --output-dir /outputs/facm_stage2
```

Evaluation generates images for 100 classes and downloads the same ImageNet
validation references used on A100. FID and KID are written to
`outputs/facm_stage2/imagenet_class_fid_mlu590/metrics.json`.

```bash
python3 evaluation/imagenet_class_fid/evaluate_MLU590.py --model facm_stage2
```
