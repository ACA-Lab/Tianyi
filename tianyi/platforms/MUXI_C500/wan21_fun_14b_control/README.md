# Wan2.1-Fun-14B-Control on MetaX C500

[Wan2.1-Fun-14B-Control](https://huggingface.co/alibaba-pai/Wan2.1-Fun-14B-Control)
generates videos from text and optional visual controls. This example uses
only the prompt. It shares the [A100 configuration](../../../models/wan21_fun_14b_control/config.json)
for BF16 inference, 50 flow-matching steps, guidance 6 and TeaCache.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned render node. Place the
[shared noise lookup table](../pyramid_flow_sd3/README.md#inference) in
`outputs/a100-trig.npz`. The first run downloads the weights from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/wan21_fun_14b_control/run.sh \
  --prompt 'a car driving down a road' --seed 42 --output /outputs/car.mp4
```

The output has 49 frames at 576 × 832 pixels and 16 fps.

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) generates 15 clips
with seeds 42–56 and averages the scores across 16 dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan21_fun_14b_control
```
