# Stable Diffusion 1.5 Inpainting on Ascend 910B

Save a photo as `outputs/input.jpg`. The runner downloads the [FP16 weights](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting) and masks the whole image. It generates a 512 × 512 result in 50 DDIM steps.

```bash
bash tianyi/platforms/Ascend_910B/sd15_inpainting/run.sh --image /outputs/input.jpg --prompt 'A lighthouse on a rocky coast' --seed 42 --output /outputs/coast.png
```

Score 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests with [ImgEdit Judge](../../../../evaluation/imgedit/).

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model sd15_inpainting
```
