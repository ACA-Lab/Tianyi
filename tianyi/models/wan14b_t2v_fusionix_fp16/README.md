# Wan14B T2V FusioniX FP16

Generate a video with the FP16 FusioniX transformer and Wan2.1 VAE. The graph uses eight UniPC steps on the simple schedule with CFG 1. Each clip contains 81 frames at 1024 × 576 and 16 FPS. The archived run used one A100. [Checkpoint](https://huggingface.co/vrgamedevgirl84/Wan14BT2VFusioniX/tree/b9793a1f84727f2f69bdffecc2f50f0abfa746a6) · [Workflow](workflow.json)

```bash
bash tianyi/models/wan14b_t2v_fusionix_fp16/run.sh --prompt 'A bear in the water' --seed 42 --output /outputs/wan14b_t2v_fusionix_fp16/bear.mp4
```

All 15 videos decoded. The mean across 16 VBench dimensions was **0.707035**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```bash
python3 evaluation/vbench_t2v/evaluate.py --model wan14b_t2v_fusionix_fp16
```
