# SD 1.5 Brightness ControlNet on MetaX C500

Brightness ControlNet uses a grayscale copy of the source photo to guide
lighting and contrast. The [shared SD 1.5 pipeline](../../../models/sd15_brightness_controlnet/README.md)
generates a 512 × 512 image in FP16. C500 uses CPU offload and sliced
attention without loading xFormers. Both archived runs allow TF32 for
FP32 matrix multiplications.

## Inference

Build the [C500 image](../whitebox_cartoonizer/README.md) and set
`MUXI_RENDER_DEVICE` to the assigned card's render node. The first run
downloads the [ControlNet weights][control] and [pipeline configuration][config]
from Hugging Face and the [SD 1.5 EMA checkpoint][base] from ModelScope.

Example input · [luminance.png](../../../models/sd15_brightness_controlnet/luminance.png)

```sh
bash tianyi/platforms/MUXI_C500/sd15_brightness_controlnet/run.sh \
  --image /workspace/tianyi/models/sd15_brightness_controlnet/luminance.png \
  --prompt 'A wooden bench in the morning light.' \
  --seed 42 --output /outputs/sd15_brightness_controlnet/edit.png
```

## Evaluation

The [ImgEdit benchmark](../../../../evaluation/imgedit/README.md) runs the
same 50 edits as A100 with CPU seeds 42–91. Each edit uses 20 UniPC steps,
guidance 7.0, ControlNet scale 1.0 and an empty negative prompt.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model sd15_brightness_controlnet
```

ImgEdit Judge scored the 50 edits **2.11/5 (0.422)** on C500 with the
Transformers 4.51.3 slow image processor. All 10 responses that violated
the rubric's ordering constraint are included in the mean.

[control]: https://huggingface.co/latentcat/control_v1p_sd15_brightness/tree/8509361eb1ba89c03839040ed8c75e5f11bbd9c5
[config]: https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14
[base]: https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5/files?Revision=1da7e88f8131250f694a8cbeaf0999d34c580318
