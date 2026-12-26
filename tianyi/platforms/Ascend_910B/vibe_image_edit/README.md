# VIBE Image Edit on Ascend 910B

Run the [VIBE checkpoint](https://huggingface.co/iitolstykh/VIBE-Image-Edit) with 20 denoising steps. Save the source as `outputs/input.jpg`.

```bash
bash tianyi/platforms/Ascend_910B/vibe_image_edit/run.sh --image /outputs/input.jpg --prompt "Paint the scene in watercolor" --output /outputs/edit.png
```

Evaluate the 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) instructions.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model vibe_image_edit
```
