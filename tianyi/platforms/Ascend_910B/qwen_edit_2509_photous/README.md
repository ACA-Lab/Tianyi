# Qwen Edit 2509 Photous on Ascend 910B

Save a photo as `outputs/input.jpg`. The runner downloads [Qwen Image Edit 2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509) with the [LoRA](https://huggingface.co/joyfox/Qwen-Image-Edit-2509-photous).

```bash
bash tianyi/platforms/Ascend_910B/qwen_edit_2509_photous/run.sh --image /outputs/input.jpg --prompt 'Make this a realistic photo.' --output /outputs/edit.png
```

Score the first 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model qwen_edit_2509_photous
```
