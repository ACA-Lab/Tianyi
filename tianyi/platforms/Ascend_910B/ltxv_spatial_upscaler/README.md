# LTX-Video 0.9.7 Spatial Upscaler on Ascend 910B

The [upscaler and VAE](https://huggingface.co/Lightricks/ltxv-spatial-upscaler-0.9.7) download on first use. The input folder should contain 8k + 1 frames in filename order. The nine example frames go from 256 × 160 to 512 × 320.

```bash
bash tianyi/platforms/Ascend_910B/ltxv_spatial_upscaler/run.sh \
    --input-dir /workspace/tianyi/models/ltxv_spatial_upscaler/upscale-small \
    --output-dir /outputs/upscaled
```

The [DAVIS evaluation](../../../../evaluation/davis_spatial_upscale/) downloads the 2017 validation frames and scores 15 clips, 495 frames in total. Mean RGB SSIM was **0.544850** on 910B and **0.544792** on A100.

```bash
python3 -m evaluation.davis_spatial_upscale.evaluate_ascend910b --model ltxv_spatial_upscaler
```
