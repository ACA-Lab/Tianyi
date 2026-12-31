# CogVideoX1.5 Prompt Camera Motion on Ascend 910B

The first run downloads [CogVideoX1.5-5B-I2V](https://huggingface.co/zai-org/CogVideoX1.5-5B-I2V/tree/46c90528707aebbe69066390b4fe7e7d24c9c2a4) and the [camera motion LoRA](https://huggingface.co/NimVideo/cogvideox1.5-5b-prompt-camera-motion/tree/9e2172c0d6fe58d209b65dc81da485061d9a078c). The [example image](../../../models/cogvideox_camera_motion/bear.jpg) produces 81 frames at 1360 × 768 and 8 fps.

```bash
bash tianyi/platforms/Ascend_910B/cogvideox_camera_motion/run.sh \
    --image /workspace/tianyi/models/cogvideox_camera_motion/bear.jpg \
    --prompt 'a brown bear in the water with a fish in its mouth' \
    --seed 42 --output /outputs/bear.mp4
```

[VBench I2V](../../../../evaluation/vbench_i2v/) downloads 15 condition images. The mean over 10 dimensions was **0.786030** on 910B and **0.781673** on A100.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model cogvideox_camera_motion
```
