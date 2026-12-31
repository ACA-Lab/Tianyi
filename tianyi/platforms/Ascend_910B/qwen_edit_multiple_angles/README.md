# Qwen Edit 2509 Multiple Angles on Ascend 910B

Save a photo as `outputs/input.jpg`. [Qwen Image Edit 2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509), the [LoRA](https://huggingface.co/dx8152/Qwen-Edit-2509-Multiple-angles) and [Lightning V1.1](https://huggingface.co/lightx2v/Qwen-Image-Lightning) download on first use.

```bash
bash tianyi/platforms/Ascend_910B/qwen_edit_multiple_angles/run.sh --image /outputs/input.jpg --prompt 'Show the scene from above.' --output /outputs/edit.png
```

On the 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests, the normalized Judge score was **0.712** on 910B and **0.702** on A100.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model qwen_edit_multiple_angles
```
