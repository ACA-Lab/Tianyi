# Boogu Image 0.1 Base

The archived A100 run used the released BF16 transformer, Qwen3-VL model, processor, VAE and FlowMatch Euler scheduler with model CPU offload. It generated 2048 × 2048 images in 50 steps with text guidance 4 and an empty negative instruction. [Model release](https://huggingface.co/Boogu/Boogu-Image-0.1-Base/tree/334ad7e5c6343d33308b306127e047b133e86926) · [Boogu implementation](https://github.com/boogu-project/Boogu-Image/tree/25f8f888298224a94e5ec2abafb98abea9031a0d) · [Generation settings](config.json)

```bash
bash tianyi/models/boogu_image_01_base/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/boogu_image_01_base/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.975**, with 80 of 80 single-object prompts and 19 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model boogu_image_01_base
```
