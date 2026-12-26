# EcomXL ControlNet on Ascend 910B

Save a photo as `outputs/input.jpg`. The runner downloads the [weights](https://huggingface.co/alimama-creative/EcomXL_controlnet_inpaint) and uses RMBG-2.0 to mask the background and restores the original foreground after editing.

```bash
bash tianyi/platforms/Ascend_910B/ecomxl_controlnet_inpaint/run.sh --image /outputs/input.jpg --prompt 'A watercolor of a fishing village at sunset.' --output /outputs/edit.png
```

Score 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests with ImgEdit Judge.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model ecomxl_controlnet_inpaint
```
