# APISR GRL-GAN 4× on Ascend 910B

The [FP32 model](https://huggingface.co/Xenova/4x_APISR_GRL_GAN_generator-onnx) upscales a 64 × 64 RGB patch to 256 × 256. Try the bundled patch or measure PSNR and SSIM on [Set14 center crops](../../../../evaluation/set14_center_sr/README.md).

```sh
tianyi/platforms/Ascend_910B/apisr_grl_gan_x4_onnx/run.sh \
  --image tianyi/models/apisr_grl_gan_x4_onnx/bench-64.png --output /outputs/apisr.png

python3 -m evaluation.set14_center_sr.evaluate_ascend910b --model apisr_grl_gan_x4_onnx
```
