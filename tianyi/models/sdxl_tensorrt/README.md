# Stable Diffusion XL TensorRT

The launcher loads the published SDXL base ONNX graphs and builds TensorRT 10.13 engines on one A100. The archived run used 1024 × 1024 images, 30 Euler steps, guidance 5, static batch 1, a CUDA graph and one warmup per prompt. The VAE is exported from the pinned base checkpoint. [ONNX weights](https://huggingface.co/stabilityai/stable-diffusion-xl-1.0-tensorrt/tree/48871878f90a757327a4b6596a3b2a6e73e08456) · [NVIDIA demo revision](https://github.com/rajeevsrao/TensorRT/tree/5cee6cbee55b8c53c6d28090c94be056fa2e1177/demo/Diffusion)

```sh
bash tianyi/models/sdxl_tensorrt/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/sdxl_tensorrt/bench.png
python3 evaluation/geneval/evaluate.py --model sdxl_tensorrt
```

GenEval accepted 78 of 80 single-object images and 15 of 20 two-object images. The category mean was **0.8625**. [Evaluation](../../../evaluation/geneval)
