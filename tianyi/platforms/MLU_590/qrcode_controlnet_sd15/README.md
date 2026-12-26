# QR Code ControlNet SD 1.5 on MLU590

This [Dion Timmer ControlNet](https://huggingface.co/DionTimmer/controlnet_qrcode-control_v1p_sd15) guides SD 1.5 with a QR bitmap and a text prompt. The launcher downloads the pinned base checkpoint from ModelScope and the ControlNet weights and base configuration from Hugging Face.

## Inference

Example input · [qr.png](../../../models/qrcode_controlnet_sd15/qr.png)

```bash
bash tianyi/platforms/MLU_590/qrcode_controlnet_sd15/run.sh \
  --image /workspace/tianyi/models/qrcode_controlnet_sd15/qr.png \
  --prompt 'A scannable black and white QR code' \
  --seed 512001 --output /outputs/qr-art.png
```

The sampler uses 100 DDIM steps at 768 × 768, guidance 7.5 and ControlNet scale 4. Model execution runs on the MLU with weights offloaded between stages.

## Evaluation

```bash
python3 evaluation/qr_art/evaluate_MLU590.py --model qrcode_controlnet_sd15
```

The evaluator builds the same synthetic QR inputs as the A100 run and scores exact payload recovery after fixed preprocessing. The report in `outputs/qrcode_controlnet_sd15/qr_art/metrics.json` scores Q02–Q10 and reports Q01 separately.
