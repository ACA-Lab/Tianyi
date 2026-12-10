# CogVideoX1.5 Prompt Camera Motion

Generate 81 frames at 1360 × 768 and 8 fps on one A100. The BF16 pipeline applies the camera-motion adapter at scale 1 and uses sequential CPU offload, VAE slicing and tiling. Each source image is resized with Lanczos before 50 DDIM steps with guidance 6 and a CPU generator. [Model release](https://huggingface.co/zai-org/CogVideoX1.5-5B-I2V/tree/46c90528707aebbe69066390b4fe7e7d24c9c2a4) · [Camera adapter](https://huggingface.co/NimVideo/cogvideox1.5-5b-prompt-camera-motion/tree/9e2172c0d6fe58d209b65dc81da485061d9a078c)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/cogvideox_camera_motion/run.sh --image /workspace/tianyi/models/cogvideox_camera_motion/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/cogvideox_camera_motion/sample.mp4
```

All 15 videos from `M001346-i2v-04` decoded successfully. The mean across the 10 VBench dimensions was **0.781673**. [Evaluation protocol](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model cogvideox_camera_motion
```
