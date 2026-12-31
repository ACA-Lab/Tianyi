# Stable Diffusion 3 Medium image-to-image on Ascend 910B

Accept the [model terms](https://huggingface.co/stabilityai/stable-diffusion-3-medium-diffusers) and sign in to Hugging Face before the first download. Save a photo as `outputs/input.jpg`. The runner resizes it to 1024 × 1024.

```bash
bash tianyi/platforms/Ascend_910B/sd3_medium_img2img/run.sh \
    --image /outputs/input.jpg --prompt 'Paint the scene in watercolor.' \
    --seed 42 --output /outputs/edit.png
```

On the first 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests, the normalized Judge score was **0.484** on 910B and **0.474** on A100.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model sd3_medium_img2img
```
