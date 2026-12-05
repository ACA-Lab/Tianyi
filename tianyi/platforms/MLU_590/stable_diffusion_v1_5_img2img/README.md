# Stable Diffusion 1.5 image-to-image (M000044)

The original SD 1.5 checkpoint edits a 512 × 512 image in FP16 with 20 PNDM steps, strength 0.75 and an MLU generator.

```bash
bash tianyi/platforms/MLU_590/stable_diffusion_v1_5_img2img/run.sh --image /outputs/photo.jpg --prompt 'Make it a watercolor' --output /outputs/sd15.png
python3 evaluation/imgedit/evaluate_MLU590.py --model stable_diffusion_v1_5_img2img
```

The archived MLU590 ImgEdit50 score was **0.482**.
