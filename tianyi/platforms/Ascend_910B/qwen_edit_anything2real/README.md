# Qwen Edit 2511 Anything2Real on Ascend 910B

Save a photo as `outputs/input.jpg`. The runner downloads [Qwen Image Edit 2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) with the [LoRA](https://huggingface.co/lrzjason/Anything2Real).

```bash
bash tianyi/platforms/Ascend_910B/qwen_edit_anything2real/run.sh --image /outputs/input.jpg --prompt 'Turn the illustration into a photograph.' --output /outputs/edit.png
```

Score the first 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model qwen_edit_anything2real
```
