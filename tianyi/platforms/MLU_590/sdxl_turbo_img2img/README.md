# SDXL-Turbo image-to-image (M001909)

The FP16 pipeline edits a 512 × 512 image with two configured Euler ancestral steps, strength 0.5, guidance 0 and an MLU generator.

```bash
bash tianyi/platforms/MLU_590/sdxl_turbo_img2img/run.sh --image /outputs/photo.jpg --prompt 'Make it a watercolor' --output /outputs/sdxl-turbo.png
python3 evaluation/imgedit/evaluate_MLU590.py --model sdxl_turbo_img2img
```

The archived MLU590 ImgEdit50 score was **0.578**.
