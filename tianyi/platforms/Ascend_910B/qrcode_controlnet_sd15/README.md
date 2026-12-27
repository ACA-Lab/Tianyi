# QR Code ControlNet SD 1.5 on Ascend 910B

The runner downloads [ControlNet](https://huggingface.co/DionTimmer/controlnet_qrcode-control_v1p_sd15) and [SD 1.5](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5).

```bash
bash tianyi/platforms/Ascend_910B/qrcode_controlnet_sd15/run.sh \
  --image /outputs/input.png --prompt "a snowy village" --output /outputs/result.png
```

Generate ten QR codes and measure exact payload recovery after preprocessing. Q01 is reserved for development.

```bash
python3 -m evaluation.qr_art.evaluate_ascend910b
```
