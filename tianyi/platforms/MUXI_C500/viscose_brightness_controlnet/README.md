# Viscose Brightness ControlNet on MetaX C500

[Brightness ControlNet](https://huggingface.co/ViscoseBean/control_v1p_sd15_brightness)
uses a grayscale map to guide the lighting in a Stable Diffusion 1.5 image.
The FP16 pipeline generates 512 × 512 images with 20 UniPC steps, guidance 7
and a ControlNet scale of 1.

## Inference

Follow the [C500 setup](../README.md#setup). The first run downloads SD 1.5 from
ModelScope and ControlNet and CLIP from Hugging Face.

Example input · [luminance.png](../../../models/viscose_brightness_controlnet/luminance.png)

```sh
bash tianyi/platforms/MUXI_C500/viscose_brightness_controlnet/run.sh \
  --image /workspace/tianyi/models/viscose_brightness_controlnet/luminance.png \
  --prompt 'a yellow ceramic mug on a wooden table' \
  --seed 42 --output /outputs/mug.png
```

## Evaluation

The [brightness benchmark](../../../../evaluation/synthetic_brightness/README.md)
generates 100 luminance maps and reports the mean Pearson correlation between
each map and the brightness of its generated image.

```sh
python3 -m evaluation.synthetic_brightness.evaluate_MUXIC500
```
