# lllyasviel/control_v11p_sd15s2_lineart_anime on Ascend 910B

Save the anime line condition image as `outputs/condition.png`. The [ControlNet checkpoint](https://huggingface.co/lllyasviel/control_v11p_sd15s2_lineart_anime/tree/9c03a1c4f055643faa78f5b6869189642b5b8f66) runs with SD 1.5 at 512 × 512.

```sh
bash tianyi/platforms/Ascend_910B/controlnet_sd15_lineart_anime_toonout25/run.sh \
  --image /outputs/condition.png --prompt "Two giraffes by a window" --output /outputs/result.png
```

The [ToonOut evaluator](../../../../evaluation/toonout_lineart/README.md) downloads 25 images from [Hugging Face](https://huggingface.co/datasets/joelseytre/toonout/tree/75aa491e642ad7259780f9ec5a10e89bd30c3a5b) and extracts their line maps.

```sh
python3 -m evaluation.coco_control.evaluate_ascend910b --model controlnet_sd15_lineart_anime_toonout25
```

| Single device | Line F1 |
| --- | ---: |
| A100 | 0.7519318204 |
| Ascend 910B2C | 0.7522272680714639 |
