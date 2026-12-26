# QR Code ControlNet SD 2.1 on MLU590

[Dion Timmer’s ControlNet](https://huggingface.co/DionTimmer/controlnet_qrcode-control_v11p_sd21) uses the same QR bitmap as the starting image and the control map. The [SD 2.1 settings](../../../models/qrcode_controlnet_sd21/config.json) request 100 DDIM steps at 768 × 768. Strength 0.9 leaves 90 denoising steps, with guidance 20 and control scale 1.5.

## Inference

The launcher downloads ControlNet from Hugging Face and Stable Diffusion 2.1 from ModelScope. Model components move to the MLU as needed for FP16 inference.

Example input · [qr.png](../../../models/qrcode_controlnet_sd21/qr.png)

```sh
bash tianyi/platforms/MLU_590/qrcode_controlnet_sd21/run.sh \
  --image /workspace/tianyi/models/qrcode_controlnet_sd21/qr.png \
  --prompt 'a billboard in NYC with a qrcode' \
  --seed 42 --output /outputs/qr-art.png
```

## Evaluation

```sh
python3 evaluation/qr_art/evaluate_MLU590.py --model qrcode_controlnet_sd21
```

The evaluator builds 100 QR codes and uses seeds 42–141. OpenCV reads each generated image directly. A result counts only when the decoded text matches the original payload exactly.
