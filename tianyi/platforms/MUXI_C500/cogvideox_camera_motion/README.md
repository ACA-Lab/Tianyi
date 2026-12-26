# CogVideoX1.5 Prompt Camera Motion on MetaX C500

The [camera-motion adapter](https://huggingface.co/NimVideo/cogvideox1.5-5b-prompt-camera-motion/tree/9e2172c0d6fe58d209b65dc81da485061d9a078c)
guides the camera as [CogVideoX1.5](https://huggingface.co/zai-org/CogVideoX1.5-5B-I2V/tree/46c90528707aebbe69066390b4fe7e7d24c9c2a4)
animates a still image. The input is resized to 1360 × 768 with Lanczos.
The BF16 pipeline uses 50 DDIM steps, guidance 6 and adapter scale 1.

## Inference

Follow the [C500 setup](../README.md#setup). The first run downloads both checkpoints from Hugging Face.
Each clip has 81 frames at 8 fps.

Example input · [bear.jpg](../../../models/cogvideox_camera_motion/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/cogvideox_camera_motion/run.sh \
  --image /workspace/tianyi/models/cogvideox_camera_motion/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/camera-motion.mp4
```

## Evaluation

[VBench-I2V](../../../../evaluation/vbench_i2v/README.md) uses the same 15
image and prompt pairs as A100. The CPU scorer averages ten dimensions.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model cogvideox_camera_motion
```
