# AnimeScreencap

AnimeScreencap adds the `AnimeScreenCap` token to Stable Diffusion 2.1. The launcher downloads the published embedding and base model and runs on one A100 with CUDA 12.4. [Embedding](https://huggingface.co/Conflictx/AnimeScreencap/tree/f1ed3fc0b434e336ae97b8e685511b76a93d8041) · [Base model](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-2-1/files?Revision=e68d85a790bc000dc42b89ba6a826ac132982e21)

```sh
bash tianyi/models/anime_screencap/run.sh --prompt 'AnimeScreenCap, a riverside town at dusk' --output /outputs/anime_screencap/town.png
```

```sh
python3 evaluation/geneval/evaluate.py --model anime_screencap
```

The archived A100 run used the first 100 GenEval prompts verbatim, without the trigger token. It generated one 512 × 512 image per prompt with FP16 weights, 50 DDIM steps, guidance 7.5, and CPU seeds 42–141. GenEval scored **0.54375** across the single-object and two-object categories. This run measures prompt adherence under the standard subset and does not measure the triggered style. [GenEval protocol](../../../evaluation/geneval/README.md)
