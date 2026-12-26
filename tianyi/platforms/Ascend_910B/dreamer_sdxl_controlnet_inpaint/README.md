# Dreamer SDXL ControlNet on Ascend 910B

Save a photo as `outputs/input.jpg`. The runner downloads the [weights](https://huggingface.co/destitech/controlnet-inpaint-dreamer-sdxl) and uses the RGB input as the control image for a 768 × 1280 edit.

```bash
bash tianyi/platforms/Ascend_910B/dreamer_sdxl_controlnet_inpaint/run.sh --image /outputs/input.jpg --prompt 'A watercolor of a fishing village at sunset.' --output /outputs/edit.png
```

Score 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests with ImgEdit Judge.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model dreamer_sdxl_controlnet_inpaint
```
