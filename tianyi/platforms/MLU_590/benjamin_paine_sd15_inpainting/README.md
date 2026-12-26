# Benjamin Paine SD 1.5 Inpainting on MLU590

This [SD 1.5 inpainting checkpoint](https://modelscope.cn/models/benjamin-paine/stable-diffusion-v1-5-inpainting/files?Revision=b172781ee74ec5d779712cc00cd9bd620b318610) edits the masked part of an image. ImgEdit provides no mask, so the runner creates a white mask covering the entire image.

## Inference

Example input · [castle.jpg](../../../models/benjamin_paine_sd15_inpainting/castle.jpg)

```bash
bash tianyi/platforms/MLU_590/benjamin_paine_sd15_inpainting/run.sh \
  --image /workspace/tianyi/models/benjamin_paine_sd15_inpainting/castle.jpg \
  --prompt 'A watercolor painting of a castle on a hill.' \
  --seed 42 --output /outputs/inpaint.png
```

The first run downloads the Diffusers files from ModelScope. The pipeline resizes the photo to 512 × 512 and uses 25 DDIM steps with strength 1.0 and guidance 7.5.

## ImgEdit

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model benjamin_paine_sd15_inpainting
```

[ImgEdit](../../../../evaluation/imgedit/README.md) uses the same 50 images, instructions and seeds (42–91) as the [A100 run](../../../models/benjamin_paine_sd15_inpainting/README.md). Both pipelines run in FP16. The normalized Judge scores were **0.450** on MLU590 and **0.466** on A100.

Results go to `outputs/benjamin_paine_sd15_inpainting/imgedit50-mlu590/metrics.json`.
