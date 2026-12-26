# Lora-Daddy LTX 2.3 Transition on Ascend 910B

The runner downloads the [weights](https://huggingface.co/Lora-Daddy/LTX2.3-cum-on-face-transition) and generates 33 frames at 576 × 320 and 24 fps.

```bash
bash tianyi/platforms/Ascend_910B/ltx23_lora_daddy_transition/run.sh --image /workspace/tianyi/models/ltx23_lora_daddy_transition/bear.jpg --prompt 'A bear turns its head toward the river bank.' --seed 42 --output /outputs/bear.mp4
```

Score 15 [VBench image and prompt pairs](../../../../evaluation/vbench_i2v/) across 10 dimensions on CPU.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model ltx23_lora_daddy_transition
```
