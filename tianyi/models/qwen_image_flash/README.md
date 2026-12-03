# NVIDIA Qwen-Image-Flash

Generate 1024 × 1024 images with the bundled BF16 Qwen-Image transformer, encoder and VAE. The archived 100-prompt run used four steps, true CFG 1, a CUDA generator and sequential CPU offload on one A100. [Model](https://huggingface.co/nvidia/Qwen-Image-Flash/tree/eafac15f6140e6dd9c6031217d658ac10bfb604b) · [Configuration](config.json)

```sh
bash tianyi/models/qwen_image_flash/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/qwen_image_flash/bench.png
```

GenEval accepted 79/80 single-object images and 20/20 two-object images across 100 prompts. Mean category accuracy was **0.99375**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model qwen_image_flash
```
