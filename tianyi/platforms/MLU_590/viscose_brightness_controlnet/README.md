# ViscoseBean SD 1.5 Brightness ControlNet on MLU590

The ControlNet conditions Stable Diffusion 1.5 on a grayscale luminance map.
This launcher uses FP16, 512 × 512 output, 20 UniPC steps, guidance 7 and
ControlNet scale 1, matching the demo controls. It downloads the checkpoint
from Hugging Face and the SD 1.5 base from ModelScope.
[ControlNet checkpoint](https://huggingface.co/ViscoseBean/control_v1p_sd15_brightness/tree/90a1984d70fdc65eb13525d93e2f7252836998af)

## Inference

Example input · [luminance.png](../../../models/viscose_brightness_controlnet/luminance.png)

```sh
bash tianyi/platforms/MLU_590/viscose_brightness_controlnet/run.sh \
  --image /workspace/tianyi/models/viscose_brightness_controlnet/luminance.png \
  --prompt 'a yellow ceramic mug on a wooden table' \
  --seed 42 --output /outputs/mug.png
```

## Evaluation

```sh
python3 evaluation/synthetic_brightness/evaluate_MLU590.py --model viscose_brightness_controlnet
```

The shared evaluator generates 100 luminance ramps from a fixed seed and
measures mean Pearson correlation between the requested and generated
luminance on a 16 × 16 grid.
