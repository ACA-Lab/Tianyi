# FLUX.1-dev Abliterated v2 on MetaX C500

[FLUX.1-dev Abliterated v2](https://huggingface.co/aoxo/flux.1dev-abliteratedv2/tree/38d406ff77c7bc53496d259dc935997d9c917f01)
is a text-to-image checkpoint based on FLUX.1-dev. C500 uses the
[A100 configuration](../../../models/flux_1_dev_abliterated_v2/config.json)
with FP16 text encoders and transformer, and FP32 VAE decoding.

## Inference

Follow the [C500 setup](../README.md#setup) and run from the repository root.
The first run downloads the checkpoint from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/flux_1_dev_abliterated_v2/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

Generate one 1024 × 1024 image per prompt using 28 steps and guidance 3.5.
[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
with CPU seeds 42–141 and averages the single-object and two-object scores.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_1_dev_abliterated_v2
```
