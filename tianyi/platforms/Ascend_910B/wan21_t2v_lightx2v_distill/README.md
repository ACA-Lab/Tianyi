# Wan2.1 T2V LightX2V Distill on Ascend 910B

Generate 81 frames at 832 × 480 with the [four-step DMD2 checkpoint](https://huggingface.co/lightx2v/Wan2.1-T2V-14B-StepDistill-CfgDistill-Lightx2v).

```bash
bash tianyi/platforms/Ascend_910B/wan21_t2v_lightx2v_distill/run.sh \
    --prompt 'A rowboat drifts under a stone bridge' --seed 42 --output /outputs/boat.mp4
```

Score the 15 [VBench prompts](../../../../evaluation/vbench_t2v/).

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model wan21_t2v_lightx2v_distill
```
