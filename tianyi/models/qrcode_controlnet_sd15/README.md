# QR Code ControlNet SD 1.5

The [Dion Timmer ControlNet](https://huggingface.co/DionTimmer/controlnet_qrcode-control_v1p_sd15/tree/4ca3cf8d9c50c4ac3b9d860f09a9d94b7a384e82) and [SD 1.5 base](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5) generate from a prompt and QR condition. This text-to-image route supplies the QR bitmap to ControlNet as its sole image input.

Example input · [qr.png](qr.png)

```bash
bash tianyi/models/qrcode_controlnet_sd15/run.sh --image /workspace/tianyi/models/qrcode_controlnet_sd15/qr.png \
    --prompt 'A scannable black and white QR code' --seed 512001 --output /outputs/qr-art.png
```

```bash
python3 evaluation/qr_art/evaluate.py --model qrcode_controlnet_sd15
```

The archived single-A100 run used 768 × 768 outputs, 100 DDIM steps, guidance 7.5 and ControlNet scale 4. The [nine-sample evaluation](../../../evaluation/qr_art/) recovered 6 of 9 payloads after fixed preprocessing. Direct decoding recovered 0 of 9.
