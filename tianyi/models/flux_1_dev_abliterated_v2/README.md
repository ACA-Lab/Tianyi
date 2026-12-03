# FLUX.1-dev Abliterated v2

Generate a 1024 × 1024 image on one A100 with FP16 on the GPU and FP32 VAE decoding. The recorded pipeline used 28 steps, guidance 3.5 and a CPU generator. [Model](https://huggingface.co/aoxo/flux.1dev-abliteratedv2/tree/38d406ff77c7bc53496d259dc935997d9c917f01) · [Checkpoint and sampling settings](config.json)

```sh
bash tianyi/models/flux_1_dev_abliterated_v2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_1_dev_abliterated_v2/bench.png
```

In the archived 100-prompt evaluation GenEval accepted 5/80 single-object and 0/20 two-object images. Mean category accuracy was **0.03125**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model flux_1_dev_abliterated_v2
```
