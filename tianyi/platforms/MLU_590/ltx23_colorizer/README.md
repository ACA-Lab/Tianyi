# LTX-2.3 IC-LoRA Colorizer

Colorize a grayscale video with the LTX-2.3 guide workflow. Provide a grayscale MP4
with an audio track and its first frame as a PNG. Use a silent track for footage
without audio. The runner downloads the pinned [Colorizer weights](https://huggingface.co/DoctorDiffusion/LTX-2.3-IC-LoRA-Colorizer/tree/2358e0e09a2205c6fda7f6e087757f0347d7f0ad)
and LTX-2.3 dependencies from Hugging Face.

Example inputs · [avatar-gray-motion.mp4](../../../models/ltx23_colorizer/avatar-gray-motion.mp4) · [avatar.png](../../../models/ltx23_colorizer/avatar.png)

```sh
bash tianyi/platforms/MLU_590/ltx23_colorizer/run.sh \
  --video /workspace/tianyi/models/ltx23_colorizer/avatar-gray-motion.mp4 \
  --first-frame /workspace/tianyi/models/ltx23_colorizer/avatar.png \
  --output /outputs/colorized.mp4
```

```sh
python3 evaluation/davis_colorizer/evaluate_MLU590.py --model ltx23_colorizer
```

The benchmark takes 100 fixed 17-frame windows from the
[DAVIS 2017 validation set](https://davischallenge.org/davis2017/code.html).
It uses the same grayscale inputs and seeds as the A100 benchmark and scores
the generated frames with RGB PSNR, SSIM and CDC.
