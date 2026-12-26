# ClearRealityV1 on MetaX C500

ClearRealityV1 is a SPAN model that upscales RGB images by 4×. Both platforms load the same Hugging Face checkpoint in FP32 with Spandrel 0.4.2 and process the full image. [Published checkpoint](https://huggingface.co/Kim2091/ClearRealityV1/tree/6bfd32e08342ad5d8ae5ac2fd6629a72d525c76e)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

Example input · [portrait.jpg](../../../models/clearreality_v1/portrait.jpg)

```sh
bash tianyi/platforms/MUXI_C500/clearreality_v1/run.sh \
  --image /workspace/tianyi/models/clearreality_v1/portrait.jpg \
  --output /outputs/restored.png
```

The [Commons portrait benchmark](../../../../evaluation/commons_portraits/README.md) reconstructs 96 portraits from bicubic inputs and scores full-frame RGB PSNR and SSIM. Mean PSNR was 28.0254 dB on C500 and 28.0253 dB on A100.

```sh
python3 -m evaluation.commons_portraits.evaluate_MUXIC500 --model clearreality_v1
```
