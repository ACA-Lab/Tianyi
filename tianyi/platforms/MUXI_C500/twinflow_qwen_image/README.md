# TwinFlow Qwen-Image on MetaX C500

TwinFlow Qwen-Image generates images from text in two sampling steps.
The [A100 loader](../../../models/twinflow_qwen_image/infer.py) downloads the
[Qwen-Image weights](https://huggingface.co/inclusionAI/TwinFlow/tree/d8b275c0e74b55445f703efb755b247ab8def220) from Hugging Face.
Both platforms use BF16 with model CPU offload.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated card.
The [native sampler](https://github.com/inclusionAI/TwinFlow/tree/a109a71b19634d9c5d5c45c3587d36b19f014917)
generates a 768 × 1024 image with guidance set to zero. The seed controls
the initial noise. The sampler draws additional noise from the CPU random
stream at each step, so repeated runs can produce different images.

```sh
bash tianyi/platforms/MUXI_C500/twinflow_qwen_image/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/README.md)
with seeds 42–141. The evaluator reports the mean of single-object and
two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model twinflow_qwen_image
```
