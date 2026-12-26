# UltraSharp on MetaX C500

UltraSharp is an ESRGAN model for 4× RGB image super-resolution. Both platforms use Spandrel 0.4.2 and the same Hugging Face checkpoint for full-frame FP32 inference. [Published checkpoint](https://huggingface.co/Kim2091/UltraSharp/tree/920fe218c211f831b43cb30327f203e2b59f5dab)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

Example input · [portrait.jpg](../../../models/ultrasharp/portrait.jpg)

```sh
bash tianyi/platforms/MUXI_C500/ultrasharp/run.sh \
  --image /workspace/tianyi/models/ultrasharp/portrait.jpg \
  --output /outputs/restored.png
```

The [Commons portrait benchmark](../../../../evaluation/commons_portraits/README.md) uses 96 bicubic inputs and scores full-frame RGB PSNR and SSIM. Mean PSNR was 27.2273 dB on C500 and 27.2247 dB on A100.

```sh
python3 -m evaluation.commons_portraits.evaluate_MUXIC500 --model ultrasharp
```
