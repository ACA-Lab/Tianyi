# Spectral Forcing JiT-700M on MLU590

[Spectral Forcing](https://github.com/WeichenFan/Spectral_Forcing) generates
256 × 256 ImageNet images from class labels. The runner uses the first EMA from
the 60-epoch checkpoint on Hugging Face, with 50 Heun steps, BF16 autocast and
CFG 2.9 over the interval 0.1–1.0.

Build the shared image and generate an image for class 207 from the repository
root. The example saves `outputs/spectral_forcing/000.png`.

```bash
docker build -t tianyi:mlu590-comfyui -f dockerfiles/Dockerfile_MLU590 dockerfiles/
bash tianyi/platforms/MLU_590/spectral_forcing_700m/run.sh \
    --class-labels 207 --seed 42 --output-dir /outputs/spectral_forcing
```

The evaluator generates one image per class in the 100-class subset and
downloads the same ImageNet reference images used by A100.

```bash
python3 evaluation/imagenet_class_fid/evaluate_MLU590.py --model spectral_forcing_700m
```
