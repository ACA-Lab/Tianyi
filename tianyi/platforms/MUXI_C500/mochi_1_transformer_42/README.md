# Mochi 1 Transformer 42 on MetaX C500

[NimVideo's 42-layer transformer](https://huggingface.co/NimVideo/mochi-1-transformer-42)
generates video from text using the [FastMochi](https://huggingface.co/FastVideo/FastMochi-diffusers)
text encoder, scheduler and VAE. The [A100 pipeline](../../../models/mochi_1_transformer_42/infer.py)
loads BF16 weights, offloads models to the CPU and decodes the video in tiles.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and
set `MUXI_RENDER_DEVICE` to the assigned render node. The first run downloads
both checkpoints from Hugging Face. The runner uses 64 steps and guidance
4.5 to produce 85 frames at 848 × 480 and 30 fps.

```sh
bash tianyi/platforms/MUXI_C500/mochi_1_transformer_42/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimming.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) generates 15 videos
using CPU seeds 42–56. The evaluator scores the videos on CPU and reports
the mean of 16 dimension scores.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model mochi_1_transformer_42
```
