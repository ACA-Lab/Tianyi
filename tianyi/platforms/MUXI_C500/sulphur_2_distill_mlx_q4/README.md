# Sulphur 2 Distilled MLX Q4 on MetaX C500

Sulphur 2 generates video and audio from a text prompt. The [A100 workflow](../../../models/sulphur_2_distill_mlx_q4/workflow.json) runs eight Euler ancestral CFG++ steps, doubles the spatial resolution and refines the result with three LCM steps. Both stages use the same seed.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads the [MLX Q4 weights](https://huggingface.co/MLXBits/sulphur-2-distill-mlx-q4) and [supporting models](../../../models/sulphur_2_distill_mlx_q4/config.json). Allow an extra 44.3 GB in the Hugging Face cache for the two BF16 files that ComfyUI loads.

```sh
bash tianyi/platforms/MUXI_C500/sulphur_2_distill_mlx_q4/run.sh \
  --prompt "a person swimming in ocean" --seed 42 --output /outputs/swimmer.mp4
```

## Evaluation

The [short VBench T2V evaluation](../../../../evaluation/vbench_t2v/README.md) generates one 49-frame clip per prompt at 1024 × 576 and 24 fps. It uses seeds 42–56 and averages 16 visual dimensions on CPU.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model sulphur_2_distill_mlx_q4
```
