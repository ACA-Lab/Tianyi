# Stable Diffusion 3.5 Large TensorRT

```sh
tianyi/models/sd35_large_tensorrt/run.sh --prompt "a photo of a bench" --output /outputs/bench.png
python3 -m evaluation.geneval.evaluate --model sd35_large_tensorrt
```

Accept the publisher's terms on Hugging Face before the first download. The launcher builds the BF16 TensorRT engines on the first run and keeps them with the run outputs. The archived run used one A100 with static batch size 1, low-VRAM execution, 30 steps, guidance 3.5 and 1024 × 1024 images.

Run `M001919-t2i-01` scored **0.925** on GenEval100, with 80 of 80 single-object prompts and 17 of 20 two-object prompts correct. [ONNX weights](https://huggingface.co/stabilityai/stable-diffusion-3.5-large-tensorrt/tree/cf609ae888e5a244ea39516d04b4afcddd9ed540) · [NVIDIA source](https://github.com/NVIDIA/TensorRT/tree/6a92d4ec9ef5267d4858d876ef935b4a75d3bd5a/demo/Diffusion) · [GenEval protocol](../../../evaluation/geneval/README.md)
