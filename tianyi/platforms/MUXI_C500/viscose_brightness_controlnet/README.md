# Viscose Brightness ControlNet on MetaX C500

This ControlNet uses a grayscale luminance map and a text prompt to guide Stable Diffusion 1.5. Both runners generate 512 × 512 images in FP16 with 35 UniPC steps, `leading` timestep spacing, guidance 7 and a ControlNet scale of 0.45. [ControlNet checkpoint](https://huggingface.co/ViscoseBean/control_v1p_sd15_brightness/tree/90a1984d70fdc65eb13525d93e2f7252836998af) · [SD 1.5 checkpoint](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5/files?Revision=1da7e88f8131250f694a8cbeaf0999d34c580318)

Build the shared C500 image, set `MUXI_RENDER_DEVICE` to the allocated render node and place the luminance map in the output directory.

```sh
bash tianyi/platforms/MUXI_C500/viscose_brightness_controlnet/run.sh \
  --image /outputs/luminance.png --prompt 'a yellow ceramic mug' \
  --seed 42 --output /outputs/mug.png
```

On 100 synthetic luminance ramps, the mean spatial Pearson correlation was **0.84151** on C500 and **0.84458** on A100 with the same `leading` schedule. [Evaluation protocol](../../../../evaluation/synthetic_brightness/README.md)

```sh
python3 -m evaluation.synthetic_brightness.evaluate_MUXIC500
```
