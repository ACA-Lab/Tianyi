# SDXL 1.0 Inpainting 0.1 on Ascend 910B

Save a photo as `outputs/input.jpg`. The runner downloads the [weights](https://huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1) and uses a white mask over the full 1024 × 1024 image.

```bash
bash tianyi/platforms/Ascend_910B/sdxl_inpainting_0_1/run.sh --image /outputs/input.jpg --prompt 'A watercolor of a fishing village at sunset.' --output /outputs/edit.png
```

Score 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests with ImgEdit Judge.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model sdxl_inpainting_0_1
```
