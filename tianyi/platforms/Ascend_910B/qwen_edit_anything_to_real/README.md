# Anything2Real Alpha on Ascend 910B

Save an image as `outputs/input.jpg`. The runner loads [Qwen Image Edit 2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509) and the [Alpha LoRA](https://huggingface.co/lrzjason/QwenEdit-Anything2Real_Alpha) at weight 0.8.

```bash
bash tianyi/platforms/Ascend_910B/qwen_edit_anything_to_real/run.sh --image /outputs/input.jpg --prompt 'Make this drawing look like a photograph.' --output /outputs/edit.png
python3 -m evaluation.imgedit.evaluate_ascend910b --model qwen_edit_anything_to_real
```
