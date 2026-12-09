# SDXL 1.0 ONNX on MetaX C500

This entry runs the published SDXL 1.0 graphs on C500 through PyTorch. It uses the same CLIP and UNet graphs and the same VAE weights as the A100 TensorRT route.
Both platforms generate 1024 × 1024 images with 30 Euler steps, guidance 5 and a GPU random generator. The VAE decodes in FP32.
[Published ONNX graphs](https://huggingface.co/stabilityai/stable-diffusion-xl-1.0-tensorrt/tree/48871878f90a757327a4b6596a3b2a6e73e08456) · [SDXL base components](https://modelscope.cn/models/stabilityai/stable-diffusion-xl-base-1.0)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/sdxl_tensorrt/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/sdxl_tensorrt/bench.png
```

Run the same 100 GenEval prompts and seeds as A100.
C500 scored **0.8375** and A100 scored **0.8625**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sdxl_tensorrt
```
