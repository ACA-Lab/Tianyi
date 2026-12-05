# FLUX.2 Klein 9B (M000234)

Accept the [Hugging Face access terms](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B) and export `HF_TOKEN` before downloading the checkpoint. The BF16 pipeline uses model CPU offload. It produces a 1024 × 1024 image in four steps with an MLU generator.

```bash
bash tianyi/platforms/MLU_590/flux2_klein_9b_edit/run.sh --image /outputs/photo.jpg --prompt 'Make it a watercolor' --output /outputs/klein.png
python3 evaluation/imgedit/evaluate_MLU590.py --model flux2_klein_9b_edit
```

The archived MLU590 ImgEdit50 score was **0.790**.
