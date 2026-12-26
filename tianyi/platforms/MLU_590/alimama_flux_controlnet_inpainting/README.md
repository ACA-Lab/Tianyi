# Alimama FLUX.1-dev ControlNet Inpainting Beta on MLU590

The author's ControlNet edits an RGB image using a mask. This benchmark entry uses a white mask covering the whole source image. The launcher downloads the fixed FLUX.1-dev and ControlNet weights from ModelScope. It generates a 1024 × 1024 image in BF16 using 30 steps, ControlNet strength 1 and guidance 3.5.

## Inference

Example input · [castle.jpg](../../../models/alimama_flux_controlnet_inpainting/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/alimama_flux_controlnet_inpainting/run.sh \
  --image /workspace/tianyi/models/alimama_flux_controlnet_inpainting/castle.jpg \
  --prompt 'A watercolor painting of a castle on a hill.' \
  --seed 42 --output /outputs/inpaint.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model alimama_flux_controlnet_inpainting
```

The evaluator downloads the 50 ImgEdit fixtures from Hugging Face and scores the edits with ImgEdit Judge on MLU590. Both archived runs scored 0.494. Metrics and Judge replies are saved under `outputs/alimama_flux_controlnet_inpainting/imgedit50-mlu590/`. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)
