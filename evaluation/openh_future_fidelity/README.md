# Open-H future-frame fidelity

Cosmos-H predicts the first 12 future frames in each of 15 CMR Versius
test episodes. Both platforms use the same [episode list](fixtures.json),
seed 42 and action sequences from [Open-H](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Open-H-Embodiment).
FFmpeg excludes the observed frame and compares the two 512 × 288 halves
of each video. The primary score is the mean SSIM over 180 future frames.
It measures visual similarity only.

## A100

Follow the [A100 setup](../../tianyi/models/cosmos_h_surgical_simulator/README.md)
and run from the repository root.

```sh
python3 -m evaluation.openh_future_fidelity.evaluate
```

## MetaX C500

Follow the [C500 setup](../../tianyi/platforms/MUXI_C500/cosmos_h_surgical_simulator/README.md).
The evaluator prepares the data, runs inference on one card and scores the videos
on CPU. It writes `metrics.json` under `outputs/cosmos_h_surgical/openh_test15_muxic500`.

```sh
python3 -m evaluation.openh_future_fidelity.evaluate_MUXIC500
```
