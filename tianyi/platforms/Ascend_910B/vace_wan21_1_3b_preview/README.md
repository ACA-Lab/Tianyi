# VACE-Wan2.1-1.3B-Preview on Ascend 910B

The runner downloads [VACE Preview](https://huggingface.co/ali-vilab/VACE-Wan2.1-1.3B-Preview) and generates 81 frames at 16 fps from one reference image.

```bash
bash tianyi/platforms/Ascend_910B/vace_wan21_1_3b_preview/run.sh \
  --image /workspace/tianyi/models/vace_wan21_1_3b_preview/bear.jpg \
  --prompt 'a brown bear catching a fish' --seed 42 --output /outputs/sample.mp4
```

Evaluate the 15 [VBench-I2V](../../../../evaluation/vbench_i2v/) image and prompt pairs.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model vace_wan21_1_3b_preview
```
