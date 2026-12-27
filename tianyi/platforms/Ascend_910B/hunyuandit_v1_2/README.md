# HunyuanDiT v1.2

The first run downloads [HunyuanDiT v1.2](https://huggingface.co/Tencent-Hunyuan/HunyuanDiT-v1.2-Diffusers).

```bash
tianyi/platforms/Ascend_910B/hunyuandit_v1_2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Evaluate the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model hunyuandit_v1_2
```
