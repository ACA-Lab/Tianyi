# Wan14B T2V FusioniX FP16 on MLU590

FusioniX is an FP16 Wan2.1 text-to-video checkpoint. The ComfyUI workflow uses the Wan2.1 VAE and generates 81 frames at 1024 × 576 and 16 fps. It runs eight UniPC steps with the simple schedule, shift 1 and CFG 1. [Checkpoint](https://huggingface.co/vrgamedevgirl84/Wan14BT2VFusioniX/tree/b9793a1f84727f2f69bdffecc2f50f0abfa746a6) · [Workflow](../../../models/wan14b_t2v_fusionix_fp16/workflow.json)

```sh
bash tianyi/platforms/MLU_590/wan14b_t2v_fusionix_fp16/run.sh --prompt 'A bear in the water' --seed 42 --output /outputs/wan14b_t2v_fusionix_fp16/bear.mp4
```

The 15-prompt VBench T2V run averaged **0.707074** on MLU590 and **0.707035** on A100 across 16 dimensions.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model wan14b_t2v_fusionix_fp16
```
