# FLUX AWPortraitCN2 LoRA

Apply the AWPortraitCN2 LoRA to FLUX.1-dev on one A100. The archived settings used BF16 with model CPU offload, 512 × 512 pixels, 20 steps and a 256-token T5 limit. Guidance was 3.5 with a CUDA generator. [Adapter](https://huggingface.co/Shakker-Labs/AWPortraitCN2/tree/b6752fb54d0539dd2775d921e6d9a7a3b081e176) · [Sampling settings](config.json)

```sh
bash tianyi/models/shakker_awportrait_cn2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/shakker_awportrait_cn2/bench.png
```

GenEval accepted 79/80 single-object images and 14/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.84375**. [Evaluation protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model shakker_awportrait_cn2
```
