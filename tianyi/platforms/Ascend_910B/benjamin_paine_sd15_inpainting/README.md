# Benjamin Paine SD 1.5 inpainting on Ascend 910B

Save a photo as `outputs/input.jpg`. The runner downloads the [weights](https://modelscope.cn/models/benjamin-paine/stable-diffusion-v1-5-inpainting) and masks the entire 512 × 512 image.

```bash
bash tianyi/platforms/Ascend_910B/benjamin_paine_sd15_inpainting/run.sh --image /outputs/input.jpg --prompt 'A watercolor of a fishing village at sunset.' --output /outputs/edit.png
```

Score 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests with ImgEdit Judge.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model benjamin_paine_sd15_inpainting
```
