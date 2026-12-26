# APISR GRL-GAN 4× ONNX on MetaX C500

APISR is an anime super-resolution model. This FP32 export takes a 64 × 64 RGB patch and produces a 256 × 256 image. The C500 entry point loads the same ONNX checkpoint as A100 and supplies shape metadata and optional Clip bounds for the PyTorch runtime. [Published checkpoint](https://huggingface.co/Xenova/4x_APISR_GRL_GAN_generator-onnx/tree/5e55535f4fce1f4b3e4ab1c24835b86f08e7ba8f)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

Example input · [bench-64.png](../../../models/apisr_grl_gan_x4_onnx/bench-64.png)

```sh
bash tianyi/platforms/MUXI_C500/apisr_grl_gan_x4_onnx/run.sh \
  --image /workspace/tianyi/models/apisr_grl_gan_x4_onnx/bench-64.png \
  --output /outputs/apisr.png
```

The [Set14 benchmark](../../../../evaluation/set14_center_sr/README.md) evaluates 14 center patches. Mean luminance PSNR was 20.2402 dB on C500 and 20.2405 dB on A100.

```sh
python3 -m evaluation.set14_center_sr.evaluate_MUXIC500 --model apisr_grl_gan_x4_onnx
```
