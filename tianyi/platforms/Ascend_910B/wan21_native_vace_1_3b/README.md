# Wan2.1 Native VACE 1.3B on Ascend 910B

The [Wan2.1 CLI](https://github.com/Wan-Video/Wan2.1/tree/9737cba9c1c3c4d04b33fcad41c111989865d315) uses the image as a subject reference. The first run downloads the [VACE checkpoint](https://huggingface.co/Wan-AI/Wan2.1-VACE-1.3B/tree/574e6a744642ce3bee319afc31496b88bde8aac4).

```sh
bash tianyi/platforms/Ascend_910B/wan21_native_vace_1_3b/run.sh \
  --image /workspace/tianyi/models/wan21_native_vace_1_3b/bear.jpg \
  --prompt 'a bear catching a fish' --seed 42 --output /outputs/bear.mp4
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model wan21_native_vace_1_3b
```

Each of the 15 [VBench I2V](../../../../evaluation/vbench_i2v/) clips has 81 frames at 832 × 480 and 16 fps. The ten-dimension mean was **0.741412** on 910B and **0.737794** on A100.
