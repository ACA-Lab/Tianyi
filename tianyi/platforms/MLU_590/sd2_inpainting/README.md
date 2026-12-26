# Stable Diffusion 2 Inpainting on MLU590

[Stable Diffusion 2 Inpainting](https://huggingface.co/sd2-community/stable-diffusion-2-inpainting/tree/5f74973cbb64c8568780732c17f43eb269d63a0d) uses a nine-channel UNet to fill masked regions. The ImgEdit route covers the full source image with a white mask. It runs the pinned FP16 components with 50 requested PNDM steps, guidance 7.5 and strength 1.0 at 512 × 512.

## Inference

The launcher downloads the pinned checkpoint.

Example input · [castle.jpg](../../../models/sd2_inpainting/castle.jpg)

```bash
tianyi/platforms/MLU_590/sd2_inpainting/run.sh \
  --image /workspace/tianyi/models/sd2_inpainting/castle.jpg \
  --prompt 'A watercolor painting of a castle on a hill.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model sd2_inpainting
```

On the same 50 ImgEdit cases, MLU590 scored 0.460 and A100 scored 0.456.
