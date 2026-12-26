# Qwen Edit 2511 Multiple Angles on Ascend 910B

Save a photo as `outputs/input.jpg`. The runner downloads [Qwen Image Edit 2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) with the [LoRA](https://huggingface.co/fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA).

```bash
bash tianyi/platforms/Ascend_910B/qwen_edit_2511_multiple_angles/run.sh --image /outputs/input.jpg --prompt 'Show the scene from above.' --output /outputs/edit.png
```

Score the first 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model qwen_edit_2511_multiple_angles
```
