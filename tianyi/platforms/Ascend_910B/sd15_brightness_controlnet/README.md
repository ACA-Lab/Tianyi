# SD 1.5 Brightness ControlNet on Ascend 910B

Save a photo as `outputs/input.jpg`. The runner downloads [ControlNet](https://huggingface.co/latentcat/control_v1p_sd15_brightness) from Hugging Face and [SD 1.5](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5) from ModelScope.

```bash
bash tianyi/platforms/Ascend_910B/sd15_brightness_controlnet/run.sh --image /outputs/input.jpg --prompt 'Turn the photo into a watercolor.' --output /outputs/edit.png
```

Score 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests with ImgEdit Judge.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model sd15_brightness_controlnet
```
