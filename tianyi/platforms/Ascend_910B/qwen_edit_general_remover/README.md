# Qwen Edit General Remover on Ascend 910B

Save a photo as `outputs/input.jpg`. The runner resizes it to 512 × 512 and downloads [Qwen Image Edit](https://huggingface.co/Qwen/Qwen-Image-Edit) and the [removal LoRA](https://huggingface.co/starsfriday/Qwen-Image-Edit-Remover-General-LoRA).

```bash
bash tianyi/platforms/Ascend_910B/qwen_edit_general_remover/run.sh --image /outputs/input.jpg --prompt 'Remove the bicycle.' --output /outputs/edit.png
```

Score the first 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model qwen_edit_general_remover
```
