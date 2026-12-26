# 4xRealWebPhoto v4 DAT2 on MetaX C500

RealWebPhoto v4 DAT2 is a 4× photo super-resolution model. Both platforms run FP32 on full RGB inputs. C500 loads the author's safetensors checkpoint through Spandrel, and A100 runs the ONNX export from the same release. [Published weights](https://huggingface.co/Phips/4xRealWebPhoto_v4_dat2/tree/95e9cd50553951c27d86bafbdc1bc27ca8e750d2)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

Example input · [bench-128.png](../../../models/realwebphoto_dat2_x4/bench-128.png)

```sh
bash tianyi/platforms/MUXI_C500/realwebphoto_dat2_x4/run.sh \
  --image /workspace/tianyi/models/realwebphoto_dat2_x4/bench-128.png \
  --output /outputs/restored.png
```

The [DIV2K benchmark](../../../../evaluation/div2k_dat/README.md) uses 100 bicubic inputs and reports PSNR, SSIM and paired KID. Mean RGB PSNR was 25.2404 dB on C500 and 25.2413 dB on A100.

```sh
python3 -m evaluation.div2k_dat.evaluate_MUXIC500 --model realwebphoto_dat2_x4
```
