# DreamShaper 8 inpainting on Ascend 910B

Save a photo as `outputs/input.jpg`. The runner downloads the [weights](https://huggingface.co/Lykon/dreamshaper-8-inpainting) and masks the entire 512 × 512 image.

```bash
bash tianyi/platforms/Ascend_910B/dreamshaper_8_inpainting/run.sh --image /outputs/input.jpg --prompt 'A watercolor of a fishing village at sunset.' --output /outputs/edit.png
```

Score 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests with ImgEdit Judge.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model dreamshaper_8_inpainting
```
