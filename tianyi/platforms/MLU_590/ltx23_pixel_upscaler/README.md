# LTX-2.3 Pixel Spatial Upscaler on MLU590

The LTX-2.3 IC-LoRA spatial upscaler restores detail in video. The ×2
adapter takes 288 × 160 guides and outputs 576 × 320. The ×4 adapter takes
160 × 96 guides and outputs 640 × 384. Each run takes 17 ordered PNG
frames. Sampling runs on MLU590 and the tiled VAE uses FP32 on the CPU.
Accept the model's terms on Hugging Face and export `HF_TOKEN` before the
first run.
[Model weights](https://huggingface.co/Lightricks/LTX-2.3-22b-IC-LoRA-Pixel-Spatial-Upscaler/tree/1c56f36dc45963866dd955a33531416350134318)

Example input · [upsample-frames](../../../models/ltx23_pixel_upscaler/upsample-frames/)

```sh
bash tianyi/platforms/MLU_590/ltx23_pixel_upscaler/run.sh \
  --scale 2 \
  --guides /workspace/tianyi/models/ltx23_pixel_upscaler/upsample-frames \
  --output /outputs/upscaled.mp4
```

The evaluator downloads DAVIS 2017 and reports RGB PSNR and SSIM for both
scales. It crops the 32-pixel reflection pad from the ×4 output before
scoring and reports a Lanczos baseline. [DAVIS 2017](https://davischallenge.org/davis2017/code.html)

```sh
python3 evaluation/davis_pixel_upscaler/evaluate_MLU590.py --model ltx23_pixel_upscaler
```
