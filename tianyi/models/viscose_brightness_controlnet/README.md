# ViscoseBean SD 1.5 Brightness ControlNet

Generate an image from a caption and a grayscale luminance map. Inference uses FP16, 512 × 512 output, 35 UniPC steps with `leading` timestep spacing, guidance 7 and a ControlNet scale of 0.45. [ControlNet checkpoint](https://huggingface.co/ViscoseBean/control_v1p_sd15_brightness/tree/90a1984d70fdc65eb13525d93e2f7252836998af)

```sh
bash tianyi/models/viscose_brightness_controlnet/run.sh --image inputs/luminance.png \
    --prompt 'a yellow ceramic mug on a wooden table' --seed 42 --output /outputs/mug.png
```

```sh
python3 evaluation/synthetic_brightness/evaluate.py
```

The benchmark uses 100 synthetic luminance ramps and one fixed product-photography prompt. It compares the condition and generated-image luminance on a 16 × 16 grid. The A100 run with `leading` timestep spacing scored **0.84457592** mean Pearson correlation and **0.96447140** quadrant-order accuracy. [Evaluation protocol](../../../evaluation/synthetic_brightness/README.md)
