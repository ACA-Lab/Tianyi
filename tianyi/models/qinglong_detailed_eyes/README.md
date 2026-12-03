# Qinglong Detailed Eyes for Z-Image

The archived run applied 270 Kohya LoRA updates to Z-Image-Turbo at weight 0.8 on one A100. It generated 512 × 512 images in BF16 with model CPU offload, eight steps, guidance 0 and a CPU generator. [Base checkpoint](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/tree/f332072aa78be7aecdf3ee76d5c247082da564a6) · [Adapter](https://huggingface.co/bdsqlsz/qinglong_DetailedEyes_Z-Image/tree/cf2ef7daebdb5c2c042ea09b59b429aeba1e3bb9) · [Sampling settings](config.json)

```sh
bash tianyi/models/qinglong_detailed_eyes/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/qinglong_detailed_eyes/bench.png
```

GenEval accepted 79/80 single-object and 19/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.96875**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model qinglong_detailed_eyes
```
