# One-2-3-45 on Ascend 910B

Save a single object photo as `outputs/object.png`. The first run downloads the [One-2-3-45 checkpoints](https://huggingface.co/One-2-3-45/code), [CLIP ViT-L/14](https://github.com/openai/CLIP) and [U²-Net](https://github.com/danielgatis/rembg).

```bash
tianyi/platforms/Ascend_910B/one2345/run.sh --image /outputs/object.png --output-dir /outputs/one2345
```

The [Google Scanned Objects](https://drive.google.com/uc?id=1tKHhH-L1viCvTuBO1xg--B_ioK7JUrrE) evaluation uses the same three registered objects and seeds 42–44 as A100. It writes mean Chamfer-L1 to `outputs/one2345_gso/metrics.json`.

```bash
tianyi/platforms/Ascend_910B/one2345/run.sh --evaluate
```
