# FLUX.1 Merged

Generate a 1184 × 880 image on one A100 with BF16 with model CPU offload. The recorded pipeline used 4 steps, guidance 3.5 and a CUDA generator. [Model](https://huggingface.co/sayakpaul/FLUX.1-merged/tree/a561fd697deb88e5538ebd19e176d726012333cf) · [Checkpoint and sampling settings](config.json)

```sh
bash tianyi/models/flux_1_merged/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_1_merged/bench.png
```

In the archived 100-prompt evaluation GenEval accepted 80/80 single-object and 18/20 two-object images. Mean category accuracy was **0.95**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model flux_1_merged
```
