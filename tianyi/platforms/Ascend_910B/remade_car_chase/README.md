# Remade Car Chase on Ascend 910B

The [Car Chase LoRA](https://huggingface.co/Remade-AI/Car-chase) runs on
[Wan2.1 I2V](https://huggingface.co/Comfy-Org/Wan-2.1) with the
[Wan text encoder](https://huggingface.co/Comfy-Org/Wan-2.2).

```sh
tianyi/platforms/Ascend_910B/remade_car_chase/run.sh \
  --image /workspace/tianyi/models/remade_car_chase/bear.jpg \
  --prompt "a brown bear in the water with a fish in its mouth" --seed 42 --output /outputs/chase.mp4
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model remade_car_chase
```

The 15 [VBench I2V](../../../../evaluation/vbench_i2v/) prompts omit the trigger
`c4r ch4s3 car chase`. The ten-dimension mean was **0.838867** (A100 **0.818457**).
