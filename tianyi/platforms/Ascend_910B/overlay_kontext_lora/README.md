# Overlay Kontext LoRA on Ascend 910B

Save a photo as `outputs/input.jpg`. The runner downloads [Kontext](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev) and the [Overlay LoRA](https://huggingface.co/ilkerzgi/Overlay-Kontext-Dev-LoRA).

```bash
bash tianyi/platforms/Ascend_910B/overlay_kontext_lora/run.sh --image /outputs/input.jpg --prompt 'a glass vase on the table.' --output /outputs/edit.png
```

Score 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests with ImgEdit Judge.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model overlay_kontext_lora
```
