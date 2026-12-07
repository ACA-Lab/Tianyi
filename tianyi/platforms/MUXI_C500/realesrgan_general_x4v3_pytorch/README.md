# Real-ESRGAN General x4v3 on MetaX C500

Real-ESRGAN General x4v3 reconstructs RGB images at four times their input width and height. C500 reuses the A100 PyTorch SRVGGNetCompact implementation, FP32 weights, and 8-bit RGB output. [Published checkpoint](https://huggingface.co/swbsong/RealESRGAN/tree/550638409c7c75a8bdae46303b7798c5a73b8bcd)

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned checkpoint from Hugging Face on the first run. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
TIANYI_ASSET_DIR=/path/to/inputs bash tianyi/platforms/MUXI_C500/realesrgan_general_x4v3_pytorch/run.sh \
  --image /assets/low.png --output /outputs/restored.png
```

## Evaluation

The evaluator reconstructs 100 DIV2K center crops from their 64 × 64 bicubic inputs. Mean RGB PSNR over the full 256 × 256 crops was **23.890388 dB** on C500 and **23.891387 dB** on A100. [DIV2K center-crop evaluation](../../../../evaluation/div2k_center_sr/README.md)

```sh
python3 -m evaluation.div2k_center_sr.evaluate_MUXIC500 --model realesrgan_general_x4v3_pytorch
```
