# LTX-2.3 IC-LoRA Colorizer

Colorize a grayscale clip with the LTX-2.3 video guide workflow. Provide a grayscale MP4 with an audio track and its first frame as a PNG. Use a silent track for footage without audio. [Colorizer weights](https://huggingface.co/DoctorDiffusion/LTX-2.3-IC-LoRA-Colorizer/tree/2358e0e09a2205c6fda7f6e087757f0347d7f0ad)

Example inputs · [avatar-gray-motion.mp4](avatar-gray-motion.mp4) · [avatar.png](avatar.png)

The first frame and grayscale clip depict the same illustrated character.

```sh
bash tianyi/models/ltx23_colorizer/run.sh --video /workspace/tianyi/models/ltx23_colorizer/avatar-gray-motion.mp4 \
    --first-frame /workspace/tianyi/models/ltx23_colorizer/avatar.png --output /outputs/colorized.mp4
```

```sh
python3 evaluation/davis_colorizer/evaluate.py
```

The benchmark prepares 100 fixed 17-frame windows from DAVIS 2017 validation at 24 fps, matching the archived A100 workflow. It scores RGB references at the native output size. The archived 1,700-frame result was **20.19885 dB RGB PSNR**, **0.664675 SSIM** and **0.004343 CDC**. The published command uses one A100 and reuses the existing CUDA 12.4 image. [DAVIS 2017](https://davischallenge.org/davis2017/code.html)
