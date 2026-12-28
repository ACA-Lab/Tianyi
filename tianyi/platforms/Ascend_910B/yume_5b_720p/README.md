# Yume-5B-720P on Ascend 910B

[Yume-5B](https://huggingface.co/stdstu123/Yume-5B-720P) uses four Euler steps at 832 × 480. The sampler requests 33 frames and decodes the last eight latent frames into 29 video frames at 16 fps.

```bash
bash tianyi/platforms/Ascend_910B/yume_5b_720p/run.sh --image /workspace/tianyi/models/yume_5b_720p/input.jpg \
    --prompt "A brown bear in the water with a fish in its mouth." --seed 42
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model yume_5b_720p --expected-frames 29
```

The 15 [VBench-I2V pairs](../../../../evaluation/vbench_i2v/) scored **0.883481** across ten dimensions.
