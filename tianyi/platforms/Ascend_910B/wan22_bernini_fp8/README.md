# Wan2.2 Bernini FP8 on Ascend 910B

The [Bernini experts](https://huggingface.co/Abiray/Wan22_Bernini_FP8_Scaled) run 10 Euler steps each. The [workflow](../../../models/wan22_bernini_fp8/workflow.json) produces 17 frames at 320 × 320 and 8 fps.

```sh
tianyi/platforms/Ascend_910B/wan22_bernini_fp8/run.sh \
  --image /workspace/tianyi/models/wan22_bernini_fp8/bear.jpg \
  --prompt "a brown bear in the water with a fish in its mouth" \
  --seed 42 --output /outputs/bernini.mp4
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model wan22_bernini_fp8
```

On the 15 [VBench I2V samples](../../../../evaluation/vbench_i2v/), the mean across ten dimensions was **0.780966** on 910B and **0.781802** on A100.
