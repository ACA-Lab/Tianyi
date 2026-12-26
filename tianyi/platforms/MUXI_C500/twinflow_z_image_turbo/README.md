# TwinFlow Z-Image-Turbo on MetaX C500

TwinFlow Z-Image-Turbo generates images from text using the author's UnifiedSampler. The C500 runner uses the same BF16 model and auxiliary time embedding as A100. It generates 768 × 1024 images in four steps with guidance 0 and a CPU noise seed. [Published weights](https://huggingface.co/inclusionAI/TwinFlow-Z-Image-Turbo/tree/bbb3e268784ed4349a49ca74a22fff1c29fb0646) · [TwinFlow source](https://github.com/inclusionAI/TwinFlow/tree/a109a71b19634d9c5d5c45c3587d36b19f014917)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE`.

```sh
tianyi/platforms/MUXI_C500/twinflow_z_image_turbo/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

[GenEval](../../../../evaluation/geneval/README.md) uses the same 100 prompts and seeds as A100. The evaluator reports accuracy for single-object and two-object prompts.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model twinflow_z_image_turbo
```
