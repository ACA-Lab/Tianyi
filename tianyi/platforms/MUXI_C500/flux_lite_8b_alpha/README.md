# FLUX.1 Lite 8B Alpha on MetaX C500

FLUX.1 Lite 8B Alpha generates images from text with an eight-billion-parameter transformer.
The [A100 loader](../../../models/flux_lite_8b_alpha/infer.py) downloads
the [published weights](https://huggingface.co/Freepik/flux.1-lite-8B-alpha/tree/812d376439b6e37b0e6f6dd401b2a98b1effacdb) on first use.
The first card runs the FP16 transformer and FP32 VAE. The second runs CLIP and T5.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICES` to the two allocated render nodes, separated by a comma.
The runner uses a CPU generator and produces a 1024 × 1024 image in 28 FlowMatch Euler steps with guidance 3.5.

```sh
bash tianyi/platforms/MUXI_C500/flux_lite_8b_alpha/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/README.md)
with seeds 42–141. The evaluator reports the mean of single-object and
two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_lite_8b_alpha
```
