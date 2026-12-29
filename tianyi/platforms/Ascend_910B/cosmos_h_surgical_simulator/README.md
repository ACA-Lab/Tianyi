# Cosmos-H Surgical Simulator on Ascend 910B

The evaluation downloads 15 [Open-H](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Open-H-Embodiment) CMR Versius episodes and the [Cosmos-H](https://huggingface.co/nvidia/Cosmos-H-Surgical-Simulator), [Reason1](https://huggingface.co/nvidia/Cosmos-Reason1-7B) and [tokenizer](https://huggingface.co/nvidia/Cosmos-Predict2.5-2B) weights. Sign in to Hugging Face with access to the gated files.

```sh
python3 -m evaluation.openh_future_fidelity.evaluate_ascend910b
```

Mean SSIM over the 180 future frames was **0.758623** on 910B and **0.758560** on A100.

Replay one episode from the downloaded data.

```sh
bash tianyi/platforms/Ascend_910B/cosmos_h_surgical_simulator/run.sh \
  --dataset /outputs/cosmos_h_surgical/openh_test15_ascend910b/dataset/Surgical/cmr_surgical/cholecystectomy \
  --episodes 4553
```
