# QwenImage Rebalance V1 on Ascend 910B

The runner downloads [Rebalance V1](https://huggingface.co/lrzjason/QwenImage-Rebalance), the [Lightning V2 LoRA](https://huggingface.co/lightx2v/Qwen-Image-Lightning) and the [Qwen-Image text encoder and VAE](https://huggingface.co/Qwen/Qwen-Image). It runs eight Euler steps at 896 × 1536.

```bash
bash tianyi/platforms/Ascend_910B/qwen_image_rebalance_v1/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Evaluate on the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model qwen_image_rebalance_v1
```
