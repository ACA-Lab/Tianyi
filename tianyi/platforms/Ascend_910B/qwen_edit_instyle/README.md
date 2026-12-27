# Qwen Image Edit InStyle on Ascend 910B

Save the style reference as `outputs/input.jpg`. The runner downloads [Qwen Image Edit](https://huggingface.co/Qwen/Qwen-Image-Edit) with the [LoRA](https://huggingface.co/peteromallet/Qwen-Image-Edit-InStyle).

```bash
bash tianyi/platforms/Ascend_910B/qwen_edit_instyle/run.sh --image /outputs/input.jpg --prompt 'a ship at sunset' --output /outputs/edit.png
```

Score the first 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model qwen_edit_instyle
```
