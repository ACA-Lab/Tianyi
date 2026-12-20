# Wan2.1-Fun-1.3B-Control on MetaX C500

[Wan2.1-Fun Control](https://huggingface.co/alibaba-pai/Wan2.1-Fun-1.3B-Control)
generates videos from text with optional visual controls. This workflow
uses a prompt alone. It shares the [A100 pipeline](../../../models/wan21_fun.py)
and runs UMT5, CLIP, the transformer and the VAE in BF16. The
[configuration](config.json) selects the [VideoX-Fun writer](https://github.com/aigc-apps/VideoX-Fun/blob/faa208e8d9eee19b780b8971692c988bfbf07abb/examples/wan2.1_fun/predict_v2v_control.py#L258)
used by the matching A100 run.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned render node. Copy the
[shared A100 lookup table](../pyramid_flow_sd3/README.md#inference) to
`outputs/a100-trig.npz` so the same seed produces the same initial noise.
The first run downloads the weights from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/wan21_fun_1_3b_control/run.sh \
  --prompt 'a car driving down a road' --seed 42 --output /outputs/car.mp4
```

The runner produces 17 frames at 320 × 576 and 8 fps. It uses 20 flow
matching steps, guidance 6, shift 3, TeaCache and sequential CPU offload.

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) uses 15 prompts
with device seeds 42–56. The scorer averages 16 dimension scores.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan21_fun_1_3b_control
```
