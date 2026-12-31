# Wan2.1 VACE 14B on Ascend 910B

The first run downloads [Wan2.1 VACE 14B](https://huggingface.co/Wan-AI/Wan2.1-VACE-14B-diffusers/tree/db79b90c60bbb45ceec9e41b9d5a4df934538ac4). TorchAO quantizes the transformer weights to INT8. One RGB reference image produces 81 frames at 832 × 480 and 16 fps.

```bash
bash tianyi/platforms/Ascend_910B/wan21_vace_14b/run.sh \
    --image /workspace/tianyi/models/wan21_vace_14b/bear.jpg \
    --prompt 'a brown bear in the water with a fish in its mouth' \
    --seed 42 --output /outputs/bear.mp4
```

[VBench I2V](../../../../evaluation/vbench_i2v/) downloads 15 condition images. The mean over 10 dimensions was **0.761571** on 910B and **0.780694** on A100.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model wan21_vace_14b
```
