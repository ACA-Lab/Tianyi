# UltraSharpV2 on MetaX C500

UltraSharpV2 is a DAT model for 4× RGB image super-resolution. Both platforms use the same full-size checkpoint and FP32 inference. The C500 runner uses the Spandrel descriptor from its accepted run. [Published checkpoint](https://huggingface.co/Kim2091/UltraSharpV2/tree/2d1db39ff692c111da92112d49f833e4ad7035ae)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

Example input · [portrait.jpg](../../../models/ultrasharp_v2/portrait.jpg)

```sh
bash tianyi/platforms/MUXI_C500/ultrasharp_v2/run.sh \
  --image /workspace/tianyi/models/ultrasharp_v2/portrait.jpg \
  --output /outputs/restored.png
```

The [Commons portrait benchmark](../../../../evaluation/commons_portraits/README.md) measures full-frame RGB PSNR and SSIM across 96 bicubic inputs. Mean PSNR was 30.2617 dB on C500 and 30.2613 dB on A100.

```sh
python3 -m evaluation.commons_portraits.evaluate_MUXIC500 --model ultrasharp_v2
```
