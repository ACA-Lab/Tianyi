# SDXL InstructPix2Pix 768 on MLU590

[SDXL InstructPix2Pix](https://huggingface.co/diffusers/sdxl-instructpix2pix-768/tree/06653d47f8d22f2c2205a5884d6a24c5e76d2ca7) edits a source image from a text instruction. The runner downloads the pinned checkpoint and resizes the RGB source to 768 × 768. It uses FP16, 30 Euler steps, text guidance 3.0, and image guidance 1.5.

## Inference

Place `source.png` in `$PWD/outputs`.

```bash
tianyi/platforms/MLU_590/sdxl_instructpix2pix_768/run.sh \
    --image /outputs/source.png --prompt 'Make it look like a watercolor painting.' \
    --seed 42 --output /outputs/edited.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model sdxl_instructpix2pix_768
```

The 50 archived ImgEdit cases scored 0.520 on MLU590 and 0.526 on A100.
