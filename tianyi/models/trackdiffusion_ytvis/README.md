# TrackDiffusion YTVIS

The archived text-to-video run used the author's ModelScope UNet with all 20 track slots masked. One A100 generated 16 frames at 384 × 256 and 8 fps with 50 denoising steps and guidance 1.2.

```bash
bash tianyi/models/trackdiffusion_ytvis/run.sh --prompt "A dog crossing a field" \
    --output /outputs/trackdiffusion.mp4
python3 -m evaluation.vbench_t2v.evaluate --model trackdiffusion_ytvis
```

The 15-prompt VBench run scored **0.450205** across all 16 dimensions. [Author code](https://github.com/pixeli99/TrackDiffusion/tree/a5258136604621ae5a41ffafd338cb29812dee7c) · [ModelScope UNet](https://huggingface.co/pengxiang/trackdiffusion_ytvis/tree/d5a6bc0c500da9a341e78c26cd93dcc476775c00/modelscope_ft/unet)
