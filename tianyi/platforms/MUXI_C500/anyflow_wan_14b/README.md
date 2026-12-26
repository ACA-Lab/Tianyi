# AnyFlow Wan 14B on MetaX C500

[AnyFlow Wan 14B](https://huggingface.co/nvidia/AnyFlow-Wan2.1-T2V-14B-Diffusers)
generates 81 frames at 832 × 480 in four FlowMap steps. The C500 launcher
uses the [A100 inference entry](../../../models/anyflow_wan_14b/infer.py)
with BF16 weights, sequential CPU offload and a tiled VAE. The Diffusers
exporter writes the video at 16 fps.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated render node. Run from the
repository root. Weights download from Hugging Face on first use.

```sh
bash tianyi/platforms/MUXI_C500/anyflow_wan_14b/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/sample.mp4
```

## Evaluation

Generate the 15 [VBench](../../../../evaluation/vbench_t2v/README.md)
clips on C500 using CPU seeds 42–56.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model anyflow_wan_14b
```

Make `outputs/anyflow_wan_14b/vbench-t2v15-muxic500` available at the same
relative path on the A100 host. Use the A100 VBench image to score the saved
videos across all 16 dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model anyflow_wan_14b --score-only
```
