# Alimama FLUX ControlNet Inpainting on Ascend 910B

The runner downloads the [author pipeline](https://github.com/alimama-creative/FLUX-Controlnet-Inpainting) and [ControlNet](https://modelscope.cn/models/alimama-creative/FLUX.1-dev-Controlnet-Inpainting-Beta). It masks the full image and samples at 1024 × 1024. Save your input as `outputs/input.jpg`.

```bash
bash tianyi/platforms/Ascend_910B/alimama_flux_controlnet_inpainting/run.sh --image /outputs/input.jpg --prompt 'A watercolor of a fishing village at sunset.' --output /outputs/edit.png
```

Score 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests with ImgEdit Judge.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model alimama_flux_controlnet_inpainting
```
