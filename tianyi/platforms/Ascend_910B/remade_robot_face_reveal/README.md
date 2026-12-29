# Remade Robot Face Reveal on Ascend 910B

The [Robot Face Reveal LoRA](https://huggingface.co/Remade-AI/Robot-Face-Reveal) runs on [Wan2.1 I2V 14B](https://huggingface.co/Comfy-Org/Wan-2.1) with [UMT5](https://huggingface.co/Comfy-Org/Wan-2.2). Each clip has 33 frames at 480 × 320 and 8 fps.

```sh
tianyi/platforms/Ascend_910B/remade_robot_face_reveal/run.sh \
  --image /workspace/tianyi/models/remade_robot_face_reveal/bear.jpg \
  --prompt "a brown bear in the water with a fish in its mouth" --seed 42 --output /outputs/bear.mp4
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model remade_robot_face_reveal --expected-frames 33
```

The 15 [VBench I2V prompts](../../../../evaluation/vbench_i2v/) omit the `r8b8t1c robotic face reveal` trigger. The ten-dimension mean was **0.769202** on 910B and **0.787093** on A100.
