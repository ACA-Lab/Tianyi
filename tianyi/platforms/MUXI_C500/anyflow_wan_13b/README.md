# AnyFlow Wan 1.3B on MetaX C500

[NVIDIA AnyFlow Wan 1.3B](https://huggingface.co/nvidia/AnyFlow-Wan2.1-T2V-1.3B-Diffusers)
generates an 81-frame video from a text prompt in four FlowMap steps.
It uses the [A100 settings](../../../models/anyflow_wan_13b/config.json)
and video writer. The BF16 pipeline outputs 832 × 480 video at 16 fps.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500),
set `MUXI_RENDER_DEVICE` to the assigned card and copy the
[shared A100 lookup table](../pyramid_flow_sd3/README.md#inference)
to `outputs/a100-trig.npz` for the initial noise. The first run downloads
the checkpoint from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/anyflow_wan_13b/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimmer.mp4
```

## Evaluation

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) generates 15 clips
with seeds 42–56 and averages the 16 dimension scores on CPU.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model anyflow_wan_13b
```
