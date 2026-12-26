# Qualcomm Real-ESRGAN x4plus on MetaX C500

This Real-ESRGAN export upscales a 128 × 128 RGB patch to 512 × 512. C500 runs the released ONNX graph through PyTorch. A100 uses ONNX Runtime. Both use the same graph and weights in FP32 with TF32 disabled. The first run downloads the release archive. [Model card](https://huggingface.co/qualcomm/Real-ESRGAN-x4plus) · [Qualcomm ONNX release](https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/real_esrgan_x4plus/releases/v0.60.0/real_esrgan_x4plus-onnx-float.zip)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated card's render node. [C500 setup](../whitebox_cartoonizer/README.md)

Example input · [bench-128.png](../../../models/qai_realesrgan_x4plus/bench-128.png)

```sh
bash tianyi/platforms/MUXI_C500/qai_realesrgan_x4plus/run.sh \
  --image /workspace/tianyi/models/qai_realesrgan_x4plus/bench-128.png \
  --output /outputs/x4plus.png
```

## Evaluation

```sh
python3 -m evaluation.div2k_grid_sr.evaluate_MUXIC500 --model qai_realesrgan_x4plus
```

On 900 DIV2K validation patches, C500 scored **25.971673 dB** and A100 scored **25.971668 dB** with TF32 disabled. [DIV2K dataset and scoring](../../../../evaluation/div2k_grid_sr/README.md)
