# StereoPilot on Ascend 910B

Generate a right-eye video with [StereoPilot](https://huggingface.co/KlingTeam/StereoPilot) and [Wan 2.1](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B). The runner downloads both checkpoints.

```bash
bash tianyi/platforms/Ascend_910B/stereopilot/run.sh --requests /workspace/tianyi/models/stereopilot/sample-request.jsonl
```

Measure SIoU on [15 stereo pairs](../../../../evaluation/stereopilot_vkitti2/) from [Virtual KITTI 2](https://europe.naverlabs.com/proxy-virtual-worlds-vkitti-2/). Add `--score-only` to reuse existing videos.

```bash
python3 -m evaluation.stereopilot_vkitti2.evaluate_ascend910b
```
