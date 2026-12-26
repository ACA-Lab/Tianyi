# QR Code ControlNet SD 1.5 on MetaX C500

[Dion Timmer’s ControlNet](https://huggingface.co/DionTimmer/controlnet_qrcode-control_v1p_sd15)
guides [Stable Diffusion 1.5](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5)
with a QR bitmap. The [A100 pipeline](../../../models/qrcode_controlnet_sd15/README.md)
generates a new image from the bitmap and a prompt. The author's image-to-image
example also takes an initial photograph.

## Inference

Follow the [C500 setup](../whitebox_cartoonizer/README.md) to build the shared
image and select a card.
The first run downloads the weights and model configuration.

Example input · [qr.png](../../../models/qrcode_controlnet_sd15/qr.png)

```sh
bash tianyi/platforms/MUXI_C500/qrcode_controlnet_sd15/run.sh \
  --image /workspace/tianyi/models/qrcode_controlnet_sd15/qr.png \
  --prompt 'A scannable black and white QR code' \
  --seed 512001 --output /outputs/qr-art.png
```

Both platforms generate 768 × 768 images in FP16 with 100 DDIM steps,
guidance 7.5 and ControlNet scale 4.

## Evaluation

The [QR-art benchmark](../../../../evaluation/qr_art/README.md) generates
its own QR inputs and checks whether each output decodes to the original URL.

```sh
python3 evaluation/qr_art/evaluate_MUXIC500.py --model qrcode_controlnet_sd15
```
