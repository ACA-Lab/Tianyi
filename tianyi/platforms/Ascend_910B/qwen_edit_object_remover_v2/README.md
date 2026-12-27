# Qwen Edit 2511 Object Remover V2 on Ascend 910B

Mark the object in red and save the image as `outputs/input.jpg`. The runner downloads [Qwen Image Edit 2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) and the [Object Remover LoRA](https://huggingface.co/prithivMLmods/QIE-2511-Object-Remover-v2).

```bash
bash tianyi/platforms/Ascend_910B/qwen_edit_object_remover_v2/run.sh --image /outputs/input.jpg --prompt 'Fill the gap with grass.' --output /outputs/edit.png
```

Evaluate the first 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model qwen_edit_object_remover_v2
```
