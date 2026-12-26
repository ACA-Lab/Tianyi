# Qwen Image Edit 2511 Lightning 4-step BF16 on Ascend 910B

Save a photo as `outputs/input.jpg`. The runner downloads [Qwen Image Edit 2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) with the [LoRA](https://huggingface.co/lightx2v/Qwen-Image-Edit-2511-Lightning).

```bash
bash tianyi/platforms/Ascend_910B/qwen_edit_2511_lightning_4step/run.sh --image /outputs/input.jpg --prompt 'Add warm evening light.' --output /outputs/edit.png
```

Score the first 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model qwen_edit_2511_lightning_4step
```
