# EcomXL ControlNet on Ascend 910B

Save a photo as `outputs/input.jpg`. The runner uses [RMBG-2.0](https://huggingface.co/1038lab/RMBG-2.0) on CPU to mask the background. [EcomXL](https://huggingface.co/alimama-creative/EcomXL_controlnet_inpaint) edits it, then the runner restores the original foreground.

```bash
bash tianyi/platforms/Ascend_910B/ecomxl_controlnet_inpaint/run.sh --image /outputs/input.jpg --prompt 'A watercolor of a fishing village at sunset.' --output /outputs/edit.png
```

Score 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests with ImgEdit Judge.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model ecomxl_controlnet_inpaint
```
