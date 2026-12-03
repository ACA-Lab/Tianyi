# Nunchaku Qwen-Image INT4 R32

Run the Nunchaku INT4 transformer with the BF16 Qwen components and model CPU offload on one A100. Its rotary embeddings use the actual text sequence length. The negative prompt is a single space. The archived run used 1664 × 928 images, 50 steps, true CFG 4 and a CPU generator. [Transformer](https://huggingface.co/nunchaku-ai/nunchaku-qwen-image/tree/4d9f4f667ea571ab172e0ee29ac2c27b82a41a6b) · [Base](https://huggingface.co/Qwen/Qwen-Image/tree/75e0b4be04f60ec59a75f475837eced720f823b6) · [Configuration](config.json)

```sh
bash tianyi/models/nunchaku_qwen_image/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/nunchaku_qwen_image/bench.png
```

GenEval accepted 80/80 single-object images and 20/20 two-object images. Mean category accuracy was **1**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model nunchaku_qwen_image
```
