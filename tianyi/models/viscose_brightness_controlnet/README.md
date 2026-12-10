# ViscoseBean SD 1.5 Brightness ControlNet

Generate an image from a caption and a grayscale luminance map. The archived A100 run used FP16, 512 × 512 output, 35 UniPC steps, guidance 7 and a ControlNet scale of 0.45. [ControlNet checkpoint](https://huggingface.co/ViscoseBean/control_v1p_sd15_brightness/tree/90a1984d70fdc65eb13525d93e2f7252836998af)

Example input · [luminance.png](luminance.png)

```sh
bash tianyi/models/viscose_brightness_controlnet/run.sh --image /workspace/tianyi/models/viscose_brightness_controlnet/luminance.png \
    --prompt 'a yellow ceramic mug on a wooden table' --seed 42 --output /outputs/mug.png
```

```sh
python3 evaluation/synthetic_brightness/evaluate.py
```

The benchmark uses 100 synthetic luminance ramps and one fixed product-photography prompt. It compares the condition and generated-image luminance on a 16 × 16 grid. The archived mean Pearson correlation was **0.82410235** and quadrant-order accuracy was **0.95580589**.
