# Qwen Image Realism LoRA

Apply the realism adapter on one A100. The archived run used the original Qwen-Image text encoder and transformer with Quanto INT8 weight quantization, leaving the transformer output projection in BF16. It generated 1024 × 1024 images with 50 steps, true CFG 5, a single space as the negative prompt and a CUDA generator. [Base checkpoint](https://huggingface.co/Qwen/Qwen-Image/tree/75e0b4be04f60ec59a75f475837eced720f823b6) · [Adapter](https://huggingface.co/flymy-ai/qwen-image-realism-lora/tree/9b5a5951d4f9c998349000aeb84bc2823fc7975f) · [Sampling settings](config.json)

```sh
bash tianyi/models/qwen_image_realism/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/qwen_image_realism/bench.png
```

GenEval accepted 79/80 single-object and 18/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.94375**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model qwen_image_realism
```
