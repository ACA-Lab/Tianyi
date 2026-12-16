# Cosmos-H Surgical Simulator on MetaX C500

[Cosmos-H](https://huggingface.co/nvidia/Cosmos-H-Surgical-Simulator)
predicts 12 future frames from one observed frame and the recorded robot
actions. The C500 runner uses the [A100 configuration](../../../models/cosmos_h_surgical_simulator/config.json)
and the public BF16 checkpoint. It uses PyTorch for query and key
normalization and rotary embeddings.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500),
set `MUXI_RENDER_DEVICE` and export `HF_TOKEN` with access to the
[Cosmos tokenizer](https://huggingface.co/nvidia/Cosmos-Predict2.5-2B).
Download the CMR Versius test subset from
[Open-H](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Open-H-Embodiment)
and run the first episode.

```sh
bash scripts/run_muxic500.sh --cpu -m evaluation.openh_future_fidelity.prepare
bash tianyi/platforms/MUXI_C500/cosmos_h_surgical_simulator/run.sh \
  --dataset /outputs/dataset/Surgical/cmr_surgical/cholecystectomy \
  --episodes 4553 --seed 42
```

## Evaluation

The [Open-H evaluator](../../../../evaluation/openh_future_fidelity/README.md)
downloads the test subset, predicts one chunk per episode and measures
frame similarity over 180 future frames.

```sh
python3 -m evaluation.openh_future_fidelity.evaluate_MUXIC500
```
