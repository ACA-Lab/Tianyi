# Z-Image-Turbo

The archived run used BF16 with model CPU offload on one A100, nine steps, guidance 0 and a CUDA generator at 1024 × 1024 pixels. [Published weights](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/tree/f332072aa78be7aecdf3ee76d5c247082da564a6) · [Sampling settings](config.json)

```sh
bash tianyi/models/z_image_turbo/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/z_image_turbo/bench.png
```

GenEval accepted 80/80 single-object and 17/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.925**. The mrfakename mirror and the [Tongyi release](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/tree/f332072aa78be7aecdf3ee76d5c247082da564a6) contain the same 19 pipeline files. The independent [companion run](../mrfakename_z_image_turbo/README.md) produced 100 byte-identical images. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model z_image_turbo
```
