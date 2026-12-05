# Benjamin Paine SD 1.5 Inpainting (M000201)

The FP16 pipeline edits a 512 × 512 image through a full-frame mask with 25 DDIM steps, guidance 7.5 and an MLU generator.

```bash
bash tianyi/platforms/MLU_590/benjamin_paine_sd15_inpainting/run.sh --image /outputs/photo.jpg --prompt 'Make it a watercolor' --output /outputs/inpaint.png
python3 evaluation/imgedit/evaluate_MLU590.py --model benjamin_paine_sd15_inpainting
```

The archived MLU590 ImgEdit50 score was **0.450**.
