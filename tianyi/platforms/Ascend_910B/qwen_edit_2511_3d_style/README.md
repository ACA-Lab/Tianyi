# Qwen Edit 2511 3D Style on Ascend 910B

The runner downloads [Qwen Image Edit 2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) and the [3D Style LoRA](https://huggingface.co/tori29umai/QwenImageEdit2511_LoRA). It uses the original image size as input and generates a 768 × 768 image in 20 steps.

```bash
bash tianyi/platforms/Ascend_910B/qwen_edit_2511_3d_style/run.sh \
    --image /outputs/photo.jpg --prompt "Turn the building into a 3D model." --output /outputs/edit.png
```

Evaluate the 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model qwen_edit_2511_3d_style
```
