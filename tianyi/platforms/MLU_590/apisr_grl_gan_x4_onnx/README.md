# APISR GRL-GAN 4× on MLU590

APISR upsamples a 64 × 64 RGB patch to 256 × 256. This runner executes the [published ONNX graph](https://huggingface.co/Xenova/4x_APISR_GRL_GAN_generator-onnx/tree/5e55535f4fce1f4b3e4ab1c24835b86f08e7ba8f) with PyTorch on MLU590, using FP32 weights and the TF32 policy from the A100 execution provider.

Example input · [bench-64.png](../../../models/apisr_grl_gan_x4_onnx/bench-64.png)

```sh
bash tianyi/platforms/MLU_590/apisr_grl_gan_x4_onnx/run.sh \
  --image /workspace/tianyi/models/apisr_grl_gan_x4_onnx/bench-64.png \
  --output /outputs/restored.png
```

```sh
python3 evaluation/set14_center_sr/evaluate_MLU590.py --model apisr_grl_gan_x4_onnx
```

The benchmark scores the upscaled center patches of all 14 Set14 bicubic 4× pairs. [Dataset and scoring](../../../../evaluation/set14_center_sr/README.md)
