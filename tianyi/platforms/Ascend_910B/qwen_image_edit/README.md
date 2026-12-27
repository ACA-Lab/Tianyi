# Qwen-Image-Edit on Ascend 910B

Save an image as `outputs/input.jpg`. The runner downloads [Qwen-Image-Edit](https://huggingface.co/Qwen/Qwen-Image-Edit) and uses 50 steps.

```bash
bash tianyi/platforms/Ascend_910B/qwen_image_edit/run.sh --image /outputs/input.jpg --prompt 'Change the sky to a sunset.' --output /outputs/edit.png
```

Evaluate the 50 [ImgEdit samples](../../../../evaluation/imgedit/).

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model qwen_image_edit
```
