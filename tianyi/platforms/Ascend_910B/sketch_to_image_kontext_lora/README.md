# Sketch to Image Kontext LoRA on Ascend 910B

Save a sketch as `outputs/input.jpg`. The runner downloads [Kontext](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev) and the [Sketch to Image LoRA](https://huggingface.co/gokaygokay/Sketch-to-Image-Kontext-Dev-LoRA).

```bash
bash tianyi/platforms/Ascend_910B/sketch_to_image_kontext_lora/run.sh --image /outputs/input.jpg --prompt 'A red brick house in afternoon sunlight.' --output /outputs/edit.png
```

Score 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests with ImgEdit Judge.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model sketch_to_image_kontext_lora
```
