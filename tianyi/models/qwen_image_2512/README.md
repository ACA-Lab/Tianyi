# Qwen-Image-2512

Load the complete Diffusers release with its BF16 transformer, Qwen text encoder, tokenizer and VAE. The archived run generated 1664 × 928 images at 50 steps and true CFG 4 with a CUDA generator. It used sequential CPU offload on one A100. [Model](https://huggingface.co/Qwen/Qwen-Image-2512/tree/25468b98e3276ca6700de15c6628e51b7de54a26) · [Configuration](config.json)

```sh
bash tianyi/models/qwen_image_2512/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/qwen_image_2512/bench.png
```

GenEval accepted 80/80 single-object images and 17/20 two-object images across 100 prompts. Mean category accuracy was **0.925**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model qwen_image_2512
```
