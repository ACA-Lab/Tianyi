# Cosmos-H Surgical Simulator

```sh
tianyi/models/cosmos_h_surgical_simulator/run.sh \
  --dataset /outputs/dataset/Surgical/cmr_surgical/cholecystectomy \
  --episodes 4553 --seed 42
```

One A100 predicts a 12-frame future clip from the observed frame and the
recorded actions. The public Safetensors release carries the same checkpoint
tensors as the archived run. Use a Hugging Face account with access to the
Cosmos-Predict2.5 tokenizer. [NVIDIA checkpoint release](https://huggingface.co/nvidia/Cosmos-H-Surgical-Simulator/commit/08a27cb6be0f005057eca4db92febd5bc5329b27)

```sh
python3 evaluation/openh_future_fidelity/evaluate.py
```

The evaluation downloads 15 CMR Versius episodes from the Open-H test split
and scores 180 future frames. The archived mean FFmpeg SSIM All was
**0.7585604333**. [Open-H Embodiment](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Open-H-Embodiment)
