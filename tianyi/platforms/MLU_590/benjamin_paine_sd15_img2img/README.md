# Benjamin Paine SD 1.5 image-to-image (M000200)

Accept the [Hugging Face access terms](https://huggingface.co/benjamin-paine/stable-diffusion-v1-5) and export `HF_TOKEN` before downloading the checkpoint. The FP16 pipeline resizes the source to 768 × 512 and uses 50 PNDM steps, strength 0.75 and an MLU generator.

```bash
bash tianyi/platforms/MLU_590/benjamin_paine_sd15_img2img/run.sh --image /outputs/photo.jpg --prompt 'Make it a watercolor' --output /outputs/paine.png
python3 evaluation/imgedit/evaluate_MLU590.py --model benjamin_paine_sd15_img2img
```

The archived MLU590 ImgEdit50 score was **0.482**.
