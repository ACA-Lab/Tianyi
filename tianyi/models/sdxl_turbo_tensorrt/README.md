# SDXL Turbo TensorRT

Run the two text encoders and UNet with TensorRT 8.6.1 on one A100. The FP32
PyTorch VAE decodes 512 × 512 images after four Euler Ancestral steps at
guidance 0. The launcher downloads the published checkpoints and builds the
engines once per invocation. [ONNX graphs](https://huggingface.co/stabilityai/sdxl-turbo-tensorrt/tree/2125cd5e10d66d62fbf794c9b2e379642978a2bb) · [NVIDIA demo revision](https://github.com/rajeevsrao/TensorRT/tree/2fbf0a441dab256b7c2847ca04ec02f9296cf644/demo/Diffusion)

```sh
bash tianyi/models/sdxl_turbo_tensorrt/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/sdxl-turbo.png
python3 evaluation/geneval/evaluate.py --model sdxl_turbo_tensorrt
```

The archived GenEval run covered the first 100 prompts. It accepted 80/80
single-object and 16/20 two-object samples, for a category mean of **0.90**.
[Evaluation protocol](../../../evaluation/geneval/README.md)
