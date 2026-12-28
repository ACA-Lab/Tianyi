# Runware Qwen Image Edit on Ascend 910B

Save a photo as `outputs/input.jpg`. The runner downloads [Runware/Qwen-Image-Edit](https://huggingface.co/Runware/Qwen-Image-Edit) from Hugging Face.

```bash
bash tianyi/platforms/Ascend_910B/runware_qwen_image_edit/run.sh --image /outputs/input.jpg --prompt 'Change the sky to sunset.' --output /outputs/edit.png
```

Score the first 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model runware_qwen_image_edit
```
