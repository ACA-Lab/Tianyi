# DiffusionLight

DiffusionLight paints a reflective chrome sphere into an image to capture the scene lighting.
It runs FP16 SDXL inpainting with depth ControlNet and the author's
[LoRA](https://huggingface.co/DiffusionLight/DiffusionLight/tree/bda34823e932601b3eb9aff0276f00925cdeea46)
on one MLU590. The shared image runs the author’s iterative sampler with 30
denoising steps and exposures 0, −2.5 and −5. The launcher saves the EV 0 image.

```sh
bash tianyi/platforms/MLU_590/diffusionlight/run.sh --image /outputs/scene.png \
    --prompt 'a perfect mirrored reflective chrome ball sphere' \
    --seed 42 --output /outputs/light_probe.png
```

The evaluation downloads [50 Poly Haven panoramas](../../../../evaluation/diffusionlight_polyhaven/photos.json),
recreates the A100 perspective crops and scores the EV 0 images with ImgEdit Judge.

```sh
python3 evaluation/diffusionlight_polyhaven/evaluate_MLU590.py --model diffusionlight
```
