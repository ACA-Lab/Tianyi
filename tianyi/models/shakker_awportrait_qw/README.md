# Shakker AWPortrait-QW

Generate 1328 × 1328 portraits with AWPortrait-QW over the BF16 Qwen-Image base. The benchmark used 30 steps, true CFG 4, a CUDA generator and sequential CPU offload on one A100. The configured negative prompt matches the formal run. [Adapter](https://huggingface.co/Shakker-Labs/AWPortrait-QW/tree/d873eedefccbe8c4b075eae60cd58e552569edf7) · [Configuration](config.json)

```sh
bash tianyi/models/shakker_awportrait_qw/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/shakker_awportrait_qw/bench.png
```

GenEval accepted 79/80 single-object images and 20/20 two-object images across 100 prompts. Mean category accuracy was **0.99375**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model shakker_awportrait_qw
```
