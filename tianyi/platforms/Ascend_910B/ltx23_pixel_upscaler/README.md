# LTX-2.3 Pixel Spatial Upscaler on Ascend 910B

Use 17 PNG frames in filename order, 288 × 160 for ×2 or 160 × 96 for ×4. The checkpoint, text encoder and selected [IC-LoRA adapter](https://huggingface.co/Lightricks/LTX-2.3-22b-IC-LoRA-Pixel-Spatial-Upscaler) download on first use.

```bash
bash tianyi/platforms/Ascend_910B/ltx23_pixel_upscaler/run.sh --scale 2 \
    --guides /workspace/tianyi/models/ltx23_pixel_upscaler/upsample-frames --output /outputs/upscaled.mp4
```

The evaluation downloads [DAVIS 2017](https://davischallenge.org/davis2017/code.html) and runs both adapters on four clips. Mean RGB SSIM over positions 0, 49 and 99 was **0.286582** at ×2 and **0.203579** at ×4. Position 4 is reported separately.

```bash
python3 -m evaluation.davis_pixel_upscaler.evaluate_ascend910b
```
