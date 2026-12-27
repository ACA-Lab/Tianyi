# Qwen Edit 2511 Object Remover on Ascend 910B

Save a photo as `outputs/input.jpg`. The runner downloads [Qwen Image Edit 2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) and the [Object Remover LoRA](https://huggingface.co/prithivMLmods/Qwen-Image-Edit-2511-Object-Remover).

```bash
bash tianyi/platforms/Ascend_910B/qwen_edit_2511_object_remover/run.sh --image /outputs/input.jpg --prompt 'Remove the red toy car from the table.' --output /outputs/edit.png
```

Evaluate the first 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests at 768 × 768. All requests keep the [original negative prompt](../../../models/qwen_edit_2511_object_remover/config.json) about a red toy car and its driver.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model qwen_edit_2511_object_remover
```
