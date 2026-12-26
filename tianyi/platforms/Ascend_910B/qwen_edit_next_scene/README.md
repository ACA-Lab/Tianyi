# Qwen Edit 2509 Next Scene on Ascend 910B

Save a photo as `outputs/input.jpg`. The runner downloads [Qwen Image Edit 2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509) with the [LoRA](https://huggingface.co/lovis93/next-scene-qwen-image-lora-2509).

```bash
bash tianyi/platforms/Ascend_910B/qwen_edit_next_scene/run.sh --image /outputs/input.jpg --prompt 'Show what happens next.' --output /outputs/edit.png
```

Score the first 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model qwen_edit_next_scene
```
