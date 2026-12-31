# Qwen Image Edit 2509 White to Scene on Ascend 910B

Save a photo as `outputs/input.jpg`. The runner downloads [Qwen Image Edit 2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509) with the [LoRA](https://huggingface.co/dx8152/Qwen-Image-Edit-2509-White_to_Scene) and [Lightning V1.1](https://huggingface.co/lightx2v/Qwen-Image-Lightning).

```bash
bash tianyi/platforms/Ascend_910B/qwen_edit_white_to_scene/run.sh --image /outputs/input.jpg --prompt 'Place the object on a wooden table.' --output /outputs/edit.png
```

The first 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests use seeds 42–91 and PyTorch 2.6 CPU noise. The mean score was 0.716 on 910B and 0.726 on A100.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model qwen_edit_white_to_scene
```
