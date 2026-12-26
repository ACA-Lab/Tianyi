# CogView4 6B on MLU590

CogView4 6B generates 1024 × 1024 images with 50 FlowMatch Euler steps and guidance 3.5. Inference runs in BF16 on one MLU590, with CPU offload between stages and VAE slicing and tiling. [Hugging Face](https://huggingface.co/zai-org/CogView4-6B/tree/63a52b7f6dace7033380cd6da14d0915eab3e6b5) · [Configuration](../../../models/cogview4_6b/config.json)

```sh
bash tianyi/platforms/MLU_590/cogview4_6b/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/cogview4_6b/bench.png
```

The 100-prompt GenEval run scored **0.875** on MLU590 and **0.900** on A100.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model cogview4_6b
```
