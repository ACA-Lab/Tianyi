# CogVideoX1.5 Prompt Camera Motion on MetaX C500

This CogVideoX1.5 adapter turns a still image and a camera-motion prompt into video. Both platforms use bicubic conditioning, BF16, 50 DDIM steps, guidance 6 and a seeded CPU generator. Each video has 81 frames at 1360 × 768 and 8 fps. [Base checkpoint](https://huggingface.co/zai-org/CogVideoX1.5-5B-I2V/tree/46c90528707aebbe69066390b4fe7e7d24c9c2a4) · [Camera-motion adapter](https://huggingface.co/NimVideo/cogvideox1.5-5b-prompt-camera-motion/tree/9e2172c0d6fe58d209b65dc81da485061d9a078c)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render
node. Run these commands from the repository root.

```bash
TIANYI_ASSET_DIR=/path/to/inputs bash tianyi/platforms/MUXI_C500/cogvideox_camera_motion/run.sh \
  --image /assets/car.jpg --prompt 'Camera is moving to the left. A red car on a winding road.' \
  --seed 42 --output /outputs/camera-motion.mp4
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model cogvideox_camera_motion
```

The VBench-I2V evaluation scores 15 image and prompt pairs across ten dimensions. The bicubic runs scored **0.781882** on C500 and **0.781367** on A100. [Evaluation protocol](../../../../evaluation/vbench_i2v/README.md)
