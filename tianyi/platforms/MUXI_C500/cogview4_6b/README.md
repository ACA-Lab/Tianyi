# CogView4 6B on MetaX C500

CogView4 generates images from English and Chinese prompts. The [A100 loader](../../../models/cogview4_6b/infer.py)
downloads the [published weights](https://huggingface.co/zai-org/CogView4-6B/tree/63a52b7f6dace7033380cd6da14d0915eab3e6b5)
on first use. Both platforms use BF16 with model CPU offload, VAE slicing
and VAE tiling.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated card.
The runner generates one 1024 × 1024 image with 50 flow-matching Euler
steps and guidance 3.5.

```sh
bash tianyi/platforms/MUXI_C500/cogview4_6b/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/README.md)
with CPU seeds 42–141. The evaluator reports the mean of single-object and
two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model cogview4_6b
```
