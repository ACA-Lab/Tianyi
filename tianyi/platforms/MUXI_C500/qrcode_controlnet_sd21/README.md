# QR Code ControlNet SD 2.1 on MetaX C500

[Dion Timmer’s ControlNet](https://huggingface.co/DionTimmer/controlnet_qrcode-control_v11p_sd21)
uses the same QR bitmap as the initial image and the control image.
The [A100 pipeline](../../../models/qrcode_controlnet_sd21/infer.py) runs
[Stable Diffusion 2.1](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-2-1)
in FP16 with CPU offload.

## Inference

Build the [shared C500 image](../README.md#setup)
and select a card. The first run downloads
ControlNet from Hugging Face and the base model from ModelScope.

Example input · [qr.png](../../../models/qrcode_controlnet_sd21/qr.png)

```sh
bash tianyi/platforms/MUXI_C500/qrcode_controlnet_sd21/run.sh \
  --image /workspace/tianyi/models/qrcode_controlnet_sd21/qr.png \
  --prompt 'a billboard in NYC with a qrcode' \
  --seed 42 --output /outputs/qr-art.png
```

The [configuration](../../../models/qrcode_controlnet_sd21/config.json) sets
768 × 768 output, 100 DDIM steps, strength 0.9, guidance 20 and ControlNet
scale 1.5. With strength 0.9, the pipeline runs 90 denoising steps.

C500 uses fixed FP16 blocks for the time embeddings in both ControlNet and
the UNet. The two networks keep their CPU offload hooks.

## Evaluation

The [QR-art benchmark](../../../../evaluation/qr_art/README.md) creates 100 QR
codes and uses seeds 42–141. It reports the fraction of generated images
that OpenCV decodes to the original URL.

```sh
python3 evaluation/qr_art/evaluate_MUXIC500.py --model qrcode_controlnet_sd21
```
