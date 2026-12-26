# Cosmos-H Surgical Simulator on MLU590

Cosmos-H generates the next 12 video frames from an initial surgical frame and the robot actions recorded for that window. This port uses the Open-H CMR Versius configuration and downloads the model, Cosmos Reason1 encoder and Wan VAE from pinned Hugging Face revisions. The dataset resize uses the same CPU TorchVision version as the A100 run. Inference runs on one MLU590.

## Inference

Put the Open-H LeRobot procedure directory under `outputs`. The example runs the first test episode and writes an MP4 plus a side-by-side reference comparison.

```sh
bash tianyi/platforms/MLU_590/cosmos_h_surgical_simulator/run.sh \
  --dataset /outputs/dataset/Surgical/cmr_surgical/cholecystectomy --episodes 4553
```

## Evaluation

```sh
python3 evaluation/openh_future_fidelity/evaluate_MLU590.py --model cosmos_h_surgical_simulator
```

The evaluator downloads the fixed set of 15 CMR test episodes and scores 180 predicted frames against their paired references. Mean SSIM was 0.758415 on MLU590 and 0.758560 on A100. Outputs and per-episode results are under `outputs/cosmos_h_surgical_simulator/openh-test15-mlu590/`.
