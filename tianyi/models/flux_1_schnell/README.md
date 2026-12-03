# FLUX.1 Schnell

Generate a 1024 × 1024 image on one A100 with BF16 with model CPU offload. The recorded pipeline used 4 steps, guidance 0 and a CPU generator. The loader uses the original single-file Schnell transformer. [Model](https://huggingface.co/black-forest-labs/FLUX.1-schnell/tree/741f7c3ce8b383c54771c7003378a50191e9efe9) · [Checkpoint and sampling settings](config.json)

```sh
bash tianyi/models/flux_1_schnell/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_1_schnell/bench.png
```

In the archived 100-prompt evaluation GenEval accepted 80/80 single-object and 16/20 two-object images. Mean category accuracy was **0.9**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model flux_1_schnell
```
