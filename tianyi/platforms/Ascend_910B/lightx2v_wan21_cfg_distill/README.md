# LightX2V Wan2.1 14B StepDistill-CfgDistill on Ascend 910B

The runner downloads the [distilled Wan2.1 checkpoint](https://huggingface.co/lightx2v/Wan2.1-T2V-14B-StepDistill-CfgDistill) and generates 81 frames at 832 × 480 in four steps.

```bash
bash tianyi/platforms/Ascend_910B/lightx2v_wan21_cfg_distill/run.sh --prompt 'A heron takes off from a shallow river.' --seed 42 --output /outputs/heron.mp4
```

Score the 15 [VBench prompts](../../../../evaluation/vbench_t2v/).

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model lightx2v_wan21_cfg_distill
```
