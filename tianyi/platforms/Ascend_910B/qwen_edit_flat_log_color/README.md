# Qwen Edit 2509 Flat Log Color on Ascend 910B

The runner downloads [Qwen Image Edit 2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509) and the [Flat Log Color LoRA](https://huggingface.co/tlennon-ie/QwenEdit2509-FlatLogColor). Inputs are resized to 512 × 512. The runner adds the flat-color instruction to each prompt.

```bash
bash tianyi/platforms/Ascend_910B/qwen_edit_flat_log_color/run.sh \
    --image /outputs/photo.jpg --prompt "Keep the sky and buildings in the frame." --output /outputs/edit.png
```

Evaluate the 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model qwen_edit_flat_log_color
```
