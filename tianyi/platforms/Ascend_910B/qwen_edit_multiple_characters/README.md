# Qwen Edit 2509 Multiple Characters on Ascend 910B

Save a kitchen photo as `outputs/input.jpg`. The runner downloads [Qwen Image Edit 2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509) with the [LoRA](https://huggingface.co/YaoJiefu/multiple-characters) and [Lightning V1.1](https://huggingface.co/lightx2v/Qwen-Image-Lightning).

```bash
bash tianyi/platforms/Ascend_910B/qwen_edit_multiple_characters/run.sh --image /outputs/input.jpg --prompt 'Add two people preparing breakfast together in the kitchen.' --output /outputs/edit.png
```

Score the first 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model qwen_edit_multiple_characters
```
