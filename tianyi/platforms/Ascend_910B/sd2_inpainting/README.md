# Stable Diffusion 2 inpainting on Ascend 910B

The mask covers the entire input. Save a photo as `outputs/input.jpg`. The [weights](https://huggingface.co/sd2-community/stable-diffusion-2-inpainting) download on first use.

```bash
bash tianyi/platforms/Ascend_910B/sd2_inpainting/run.sh --image /outputs/input.jpg --prompt 'A watercolor of a fishing village at sunset.' --output /outputs/edit.png
```

Score 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests with ImgEdit Judge.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model sd2_inpainting
```
