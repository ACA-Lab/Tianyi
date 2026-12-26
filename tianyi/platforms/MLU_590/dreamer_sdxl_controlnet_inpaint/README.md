# Dreamer SDXL ControlNet Inpaint on MLU590

[Dreamer Inpainting ControlNet](https://huggingface.co/destitech/controlnet-inpaint-dreamer-sdxl/tree/e37388101f7f551a0ed5a621c0d7da434f0e0124) fills solid white regions in a conditioning image. The runner downloads the pinned FP16 ControlNet v2 and SDXL base. It renders at 768 × 1280 with 30 Euler steps, CFG 7.5 and ControlNet strength 1.0.

## Inference

Paint the region to fill solid white in the input image.

Example input · [castle.jpg](../../../models/dreamer_sdxl_controlnet_inpaint/castle.jpg)

```bash
tianyi/platforms/MLU_590/dreamer_sdxl_controlnet_inpaint/run.sh \
  --image /workspace/tianyi/models/dreamer_sdxl_controlnet_inpaint/castle.jpg \
  --prompt 'A watercolor painting of a castle on a hill.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model dreamer_sdxl_controlnet_inpaint
```

The 50 archived ImgEdit cases scored 0.500 on MLU590 and 0.510 on A100.
