# ControlNet 1.1 Tile for SD 1.5 on Ascend 910B

Save a photo as `outputs/input.jpg`. The runner downloads [ControlNet](https://huggingface.co/lllyasviel/control_v11f1e_sd15_tile) from Hugging Face and [SD 1.5](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5) from ModelScope.

```bash
bash tianyi/platforms/Ascend_910B/controlnet_sd15_tile/run.sh --image /outputs/input.jpg --prompt 'Detailed stonework, natural textures.' --output /outputs/edit.png
```

Score 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests with ImgEdit Judge.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model controlnet_sd15_tile
```
