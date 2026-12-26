# Klein 4B Zoom LoRA on MLU590

This FLUX.2 Klein 4B adapter zooms into a region marked in red. It resizes the reference image within 512 × 512 while preserving its aspect ratio. The model uses BF16, eight steps, guidance 1.0 and model CPU offload. [Adapter revision](https://huggingface.co/fal/flux-2-klein-4B-zoom-lora/tree/319512a7563ffc17845414bd8ca93a0a462aa21b) · [Base revision](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/tree/e7b7dc27f91deacad38e78976d1f2b499d76a294)

Use the shared `tianyi:mlu590-comfyui` image.

Example input · [marked-sign.png](../../../models/klein_zoom_lora/marked-sign.png)

```sh
tianyi/platforms/MLU_590/klein_zoom_lora/run.sh \
  --image /workspace/tianyi/models/klein_zoom_lora/marked-sign.png \
  --prompt 'Zoom in on the red sign.' \
  --output /outputs/zoom.png
```

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model klein_zoom_lora
```

The evaluation uses the same 50 images, prompts and seeds as A100. The Judge sees each original instruction. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)
