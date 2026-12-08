# FLUX.1 Fill (M000224)

FLUX.1 Fill edits the masked area of a source image. This adapter downloads
the archived checkpoint and configs from ModelScope. It uses BF16,
model CPU offload, CPU-seeded noise, and 50 steps at 1232 × 1632.
[Weights and license](https://modelscope.cn/models/AI-ModelScope/FLUX.1-Fill-dev)

```bash
bash tianyi/platforms/MLU_590/flux1_fill_dev/run.sh --image /outputs/photo.jpg --prompt 'Make it a watercolor' --output /outputs/fill.png
python3 evaluation/imgedit/evaluate_MLU590.py --model flux1_fill_dev
```

The archived MLU590 ImgEdit50 score was **0.512**.
