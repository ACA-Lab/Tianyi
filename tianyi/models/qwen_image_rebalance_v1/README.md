# QwenImage Rebalance V1

Load the Rebalance V1 transformer with its 1,933 FP8 tensors and apply the author’s eight-step Lightning V2 BF16 LoRA at scale 1. The text encoder uses the Qwen-Image BF16 weights. The VAE’s 194 Diffusers parameter names are mapped to their ComfyUI names. The original A100 run used 896 × 1536, eight Euler steps, the beta schedule, CFG 1 and zeroed negative conditioning. [Rebalance weights](https://huggingface.co/lrzjason/QwenImage-Rebalance/tree/cefe3c0028ebd607d7cecc7379bd0a78eb314493) · [Configuration](config.json)

```sh
bash tianyi/models/qwen_image_rebalance_v1/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/qwen_image_rebalance_v1/bench.png
```

GenEval accepted 79/80 single-object images and 20/20 two-object images. Mean category accuracy was **0.99375**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model qwen_image_rebalance_v1
```
