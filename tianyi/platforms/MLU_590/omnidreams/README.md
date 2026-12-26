# OmniDreams on MLU590

[NVIDIA OmniDreams](https://github.com/NVIDIA/flashdreams/tree/67f91af7e7744d0b208574581e0648a4c1a0d3dd/integrations_v2/omnidreams) generates a front-camera driving clip from an initial image, a prompt and 29 projected box images. The distilled model runs two BF16 denoising steps per block on one MLU590. It produces 29 frames at 1280 × 704 and 30 fps.

Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images). Set `HF_TOKEN` after accepting the access terms for [OmniDreams](https://huggingface.co/nvidia/omni-dreams-models) and [Cosmos Reason1](https://huggingface.co/nvidia/Cosmos-Reason1-7B). The first run also downloads the [LightX2V autoencoders](https://huggingface.co/lightx2v/Autoencoders).

## Inference

Example inputs · [driving-initial.jpg](../../../models/omnidreams/driving-initial.jpg) · [driving-condition](../../../models/omnidreams/driving-condition/)

```bash
bash tianyi/platforms/MLU_590/omnidreams/run.sh \
  --image /workspace/tianyi/models/omnidreams/driving-initial.jpg \
  --condition /workspace/tianyi/models/omnidreams/driving-condition \
  --prompt 'Driving scene from a front-facing car camera.' \
  --seed 42 --output /outputs/driving.mp4
```

## Evaluation

Render the 15 windows of the [CMHT dusk drive](https://macdrive.mcmaster.ca/d/2d54f23bc41f48bd9a2d/files/?p=%2Fdrive_dusk_clear_0.zip&dl=1) once with the [A100 data loader](https://github.com/ACA-Lab/Tianyi/tree/main/evaluation/cmht_omnidreams) on `main`. Ludus requires CUDA.

```bash
TIANYI_OUTPUT_DIR="$PWD/outputs/cmht15" bash scripts/run_a100.sh a100-cu124-omnidreams \
    python -m evaluation.cmht_omnidreams._dataset
```

Copy the resulting `outputs/cmht15/inputs/` directory to `outputs/omnidreams/cmht15-mlu590/inputs/` on the MLU host. The evaluator checks all 450 PNGs and uses seeds 42–56. The shared `a100-cu117-vbench-cpu` profile handles decoding and resizing on CPU with Torch 2.0.1. DINO runs in FP32 on the MLU.

```bash
python3 evaluation/cmht_omnidreams/evaluate_MLU590.py --model omnidreams
```

The VBench-I2V subject score in `metrics.json` measures consistency with the initial image and between consecutive frames. CMHT has no published test split for this task, and training overlap is unknown.
