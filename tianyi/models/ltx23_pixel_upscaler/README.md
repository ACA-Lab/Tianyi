# LTX-2.3 IC-LoRA Pixel Spatial Upscaler

Upscale a sequence of 17 PNG frames on one A100. The ×2 adapter uses 288 × 160 guides, and the ×4 adapter uses 160 × 96 guides. The loader downloads the selected adapter, LTX-2.3 base checkpoint and text encoder. [Model weights](https://huggingface.co/Lightricks/LTX-2.3-22b-IC-LoRA-Pixel-Spatial-Upscaler/tree/1c56f36dc45963866dd955a33531416350134318)

Example input · [upsample-frames](upsample-frames/)

```sh
bash tianyi/models/ltx23_pixel_upscaler/run.sh --scale 2 \
    --guides /workspace/tianyi/models/ltx23_pixel_upscaler/upsample-frames --output /outputs/upscaled.mp4
```

```sh
python3 evaluation/davis_pixel_upscaler/evaluate.py
```

The diagnostic uses four 17-frame DAVIS validation excerpts. The headline averages positions 0, 49 and 99, with position 4 reported separately. The ×4 path uses a 32-pixel reflection pad and crops that border before scoring. Archived RGB PSNR and SSIM were **15.6359 dB / 0.286515** at ×2 and **13.5174 dB / 0.204485** at ×4. The same guides resized with Lanczos scored **28.4013 dB / 0.850927** and **24.2650 dB / 0.661205**, respectively. [DAVIS 2017](https://davischallenge.org/davis2017/code.html)
