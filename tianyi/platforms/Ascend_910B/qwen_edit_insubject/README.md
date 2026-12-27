# Qwen Image Edit InSubject on Ascend 910B

Save the input image as `outputs/input.jpg`. The runner downloads [Qwen Image Edit](https://huggingface.co/Qwen/Qwen-Image-Edit) with the [LoRA](https://huggingface.co/peteromallet/Qwen-Image-Edit-InSubject).

```bash
bash tianyi/platforms/Ascend_910B/qwen_edit_insubject/run.sh --image /outputs/input.jpg --prompt 'Paint the sky orange' --output /outputs/edit.png
```

Score the first 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model qwen_edit_insubject
```
