# Qwen Edit 2511 Object Adder on Ascend 910B

Save a photo as `outputs/input.jpg`. The runner downloads [Qwen Image Edit 2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) and the [Object Adder LoRA](https://huggingface.co/prithivMLmods/Qwen-Image-Edit-2511-Object-Adder).

```bash
bash tianyi/platforms/Ascend_910B/qwen_edit_2511_object_adder/run.sh --image /outputs/input.jpg --prompt 'Add a ceramic mug to the table.' --output /outputs/edit.png
```

Evaluate the first 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests at 768 × 768. The model and judge use the same instructions.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model qwen_edit_2511_object_adder
```
