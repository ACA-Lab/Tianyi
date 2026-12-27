# Qwen-Image-Edit-Pruning on Ascend 910B

Save an image as `outputs/input.jpg`. The [pruned model](https://huggingface.co/OPPOer/Qwen-Image-Edit-Pruning) edits it in four steps.

```bash
bash tianyi/platforms/Ascend_910B/qwen_image_edit_pruning/run.sh --image /outputs/input.jpg --prompt 'Change the sky to a sunset.' --output /outputs/edit.png
python3 -m evaluation.imgedit.evaluate_ascend910b --model qwen_image_edit_pruning
```
