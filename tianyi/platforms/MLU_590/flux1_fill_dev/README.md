# FLUX.1 Fill (M000224)

Accept the [Hugging Face access terms](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev) and export `HF_TOKEN` before downloading the checkpoint. The BF16 pipeline uses model CPU offload and a CPU generator, with 50 steps at 1232 × 1632.

```bash
bash tianyi/platforms/MLU_590/flux1_fill_dev/run.sh --image /outputs/photo.jpg --prompt 'Make it a watercolor' --output /outputs/fill.png
python3 evaluation/imgedit/evaluate_MLU590.py --model flux1_fill_dev
```

The archived MLU590 ImgEdit50 score was **0.512**.
