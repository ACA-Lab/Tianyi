# SteadyDancer 14B on MetaX C500

[SteadyDancer](https://github.com/MCG-NJU/SteadyDancer) animates a reference image using two sequences of pose maps. One C500 processes the four A100 sequence shards in order. The model uses BF16, 40 UniPC steps, shift 3, text guidance 5 and pose guidance 1.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) on a host with AVX-512F and AVX-512DQ. Set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads [SteadyDancer](https://huggingface.co/MCG-NJU/SteadyDancer-14B) and the [same Wan components as A100](../../../models/steadydancer_14b/infer.py).

To match A100 noise rounding, export the shared table once on an A100. Copy `outputs/a100-trig.npz` to the C500 host's `outputs/` directory.

```sh
bash scripts/run_a100.sh a100-cu124 python3 -m tianyi.platforms.MUXI_C500.pyramid_flow_sd3.capture_trig
```

Each pose directory contains 81 images named `0000.jpg` through `0080.jpg`.

Example inputs · [sample-poses.json](../../../models/steadydancer_14b/sample-poses.json) · [full-person.jpg](../../../models/steadydancer_14b/full-person.jpg) · [pose-jpg](../../../models/steadydancer_14b/pose-jpg/) · [pose-negative](../../../models/steadydancer_14b/pose-negative/)

```sh
bash tianyi/platforms/MUXI_C500/steadydancer_14b/run.sh \
  /workspace/tianyi/models/steadydancer_14b/sample-poses.json
```

## Evaluation

The [DAVIS-2017 evaluation](../../../../evaluation/steadydancer_davis/README.md) prepares the pose maps and measures joint alignment on every fifth frame of three clips.

```sh
python3 -m evaluation.steadydancer_davis.evaluate_MUXIC500
```
