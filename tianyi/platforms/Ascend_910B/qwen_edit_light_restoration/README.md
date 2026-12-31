# Qwen Image Edit 2509 Light Restoration on Ascend 910B

Save a photo as `outputs/input.jpg`. The runner downloads [Qwen Image Edit 2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509) with the [LoRA](https://huggingface.co/dx8152/Qwen-Image-Edit-2509-Light_restoration).

```bash
bash tianyi/platforms/Ascend_910B/qwen_edit_light_restoration/run.sh --image /outputs/input.jpg --prompt 'Remove the harsh shadows.' --output /outputs/edit.png
```

The first 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests use seeds 42–91 and PyTorch 2.6 CPU noise. The mean score was 0.686 on 910B and 0.682 on A100.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model qwen_edit_light_restoration
```
