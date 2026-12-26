# SD 1.5 Brightness ControlNet on MLU590

Brightness ControlNet uses the light and dark regions of a source image
to guide a new image. The runner converts the source to grayscale and
runs SD 1.5 in FP16 on one MLU590.

## Inference

The first run downloads the
[ControlNet](https://huggingface.co/latentcat/control_v1p_sd15_brightness/tree/8509361eb1ba89c03839040ed8c75e5f11bbd9c5)
and [SD 1.5 checkpoint](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5/files?Revision=1da7e88f8131250f694a8cbeaf0999d34c580318).
Run from the repository root.

Example input · [luminance.png](../../../models/sd15_brightness_controlnet/luminance.png)

```bash
bash tianyi/platforms/MLU_590/sd15_brightness_controlnet/run.sh \
  --image /workspace/tianyi/models/sd15_brightness_controlnet/luminance.png \
  --prompt 'A wooden bench in the morning light.' \
  --seed 42 --output /outputs/sd15_brightness_controlnet/village.png
```

The [A100 configuration](../../../models/sd15_brightness_controlnet/config.json)
sets 20 UniPC steps, guidance 7 and control strength 1 at 512 × 512.
Both platforms use sliced attention and a CPU generator.

## Evaluation

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model sd15_brightness_controlnet
```

[ImgEdit-Bench](../../../../evaluation/imgedit/README.md) uses 50 source
images and seeds 42–91. The Judge compares each edit with the original
color image and its instruction.
