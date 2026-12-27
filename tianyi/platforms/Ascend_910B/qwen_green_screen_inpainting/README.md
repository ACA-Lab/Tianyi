# Qwen Green Screen Inpainting on Ascend 910B

Save an image as `outputs/input.jpg`. The [Ostris LoRA](https://huggingface.co/ostris/qwen_image_edit_inpainting) treats the entire frame as the edit region, so the runner replaces it with green before sampling.

```bash
bash tianyi/platforms/Ascend_910B/qwen_green_screen_inpainting/run.sh --image /outputs/input.jpg --prompt 'A wooden cabin beside a lake.' --output /outputs/edit.png
python3 -m evaluation.imgedit.evaluate_ascend910b --model qwen_green_screen_inpainting
```
