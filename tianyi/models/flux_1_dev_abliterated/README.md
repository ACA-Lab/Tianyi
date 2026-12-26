# FLUX.1-dev Abliterated

Generate a 1024 × 1024 image on one A100 with FP16 on the GPU and FP32 VAE decoding. The recorded pipeline used 28 steps, guidance 3.5 and a CPU generator. [Model](https://huggingface.co/aoxo/flux.1dev-abliterated/tree/9792b030e7dc1631548b441783cb96165fec5040) · [Checkpoint and sampling settings](config.json)

```sh
bash tianyi/models/flux_1_dev_abliterated/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_1_dev_abliterated/bench.png
```

The current configuration follows the publisher's example and leaves the negative prompt at the pipeline default. With this configuration, a paired 100-prompt rerun scored **0.975** on both A100 and C500. The earlier A100 run with an explicit empty negative prompt scored **1.0**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model flux_1_dev_abliterated
```
