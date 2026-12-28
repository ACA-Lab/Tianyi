# Pusa V1 on Ascend 910B

The runner downloads [Wan2.1 T2V 14B](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B) and the [Pusa V1 adapter](https://huggingface.co/RaphaelLiu/PusaV1). It uses the image as frame 0 and generates 49 frames at 256 × 256 and 25 fps.

```bash
bash tianyi/platforms/Ascend_910B/pusa_v1/run.sh \
    --image /workspace/tianyi/models/pusa_v1/bear.jpg \
    --prompt "a brown bear in the water with a fish in its mouth" \
    --seed 42 --output /outputs/pusa.mp4
```

Evaluate the 15 [VBench I2V](../../../../evaluation/vbench_i2v/) clips.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model pusa_v1
```
