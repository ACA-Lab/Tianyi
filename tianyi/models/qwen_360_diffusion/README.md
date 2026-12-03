# Qwen 360 Diffusion

The panorama LoRA runs on the BF16 Qwen-Image base with sequential CPU offload and VAE tiling. Transformers 4.51 loads the Qwen text encoder for its hidden states, so token generation configuration is skipped. The archived run used 1024 × 512 images, 12 steps, true CFG 4 and a CPU generator. [Adapter](https://huggingface.co/ProGamerGov/qwen-360-diffusion/tree/f63e5de60bd27b7d9af9c64f8c591381775ea9aa) · [Base](https://huggingface.co/Qwen/Qwen-Image/tree/75e0b4be04f60ec59a75f475837eced720f823b6) · [Configuration](config.json)

```sh
bash tianyi/models/qwen_360_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/qwen_360_diffusion/bench.png
```

GenEval accepted 79/80 single-object images and 16/20 two-object images. Mean category accuracy was **0.89375**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model qwen_360_diffusion
```
