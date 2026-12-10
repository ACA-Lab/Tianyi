# QR Code ControlNet SD 2.1

Use a QR bitmap as the source image and ControlNet condition. The launcher fetches the [Dion Timmer checkpoint](https://huggingface.co/DionTimmer/controlnet_qrcode-control_v11p_sd21/tree/c7313fb06d37b12d6d962cdb4724600029a58e9b) and the [Stable Diffusion 2.1 base](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-2-1). The FP16 pipeline uses DDIM with CPU offload.

Example input · [qr.png](qr.png)

```bash
bash tianyi/models/qrcode_controlnet_sd21/run.sh --image /workspace/tianyi/models/qrcode_controlnet_sd21/qr.png \
    --prompt 'a billboard in NYC with a qrcode' --seed 42 --output /outputs/qr-art.png
```

```bash
python3 evaluation/qr_art/evaluate.py
```

The archived [100-sample evaluation](../../../evaluation/qr_art/) used 768 × 768 outputs, 100 requested steps, guidance 20, strength 0.9 and ControlNet scale 1.5. OpenCV decoded the exact payload in 11 of 100 outputs.
