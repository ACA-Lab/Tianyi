# InstantX Qwen ControlNet Inpainting on Ascend 910B

Place `input.jpg` in `outputs/`. The runner downloads [Qwen-Image](https://huggingface.co/Qwen/Qwen-Image) and the [ControlNet](https://huggingface.co/InstantX/Qwen-Image-ControlNet-Inpainting). It uses a full-frame mask. The VAE samples independently of the initial noise seed.

```bash
bash tianyi/platforms/Ascend_910B/instantx_qwen_controlnet_inpaint/run.sh --image /outputs/input.jpg --prompt 'Make the sky pink.' --output /outputs/edit.png
```

Score all 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model instantx_qwen_controlnet_inpaint
```
