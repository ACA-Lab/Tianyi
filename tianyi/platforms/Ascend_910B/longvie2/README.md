# LongVie2 on Ascend 910B

The runner downloads [LongVie2](https://huggingface.co/Vchitect/LongVie2) and the [Wan base](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P). Each [request](../../../models/longvie2/sample-motion.json) pairs a start image with 81 frames of depth and motion controls.

```bash
bash tianyi/platforms/Ascend_910B/longvie2/run.sh --requests /workspace/tianyi/models/longvie2/sample-motion.json
```

The [MOVi-A evaluation](../../../../evaluation/movi_longvie2/) uses 20 steps instead of the default 50. It downloads [15 scenes](https://huggingface.co/datasets/frankzydou/RigidFormer-MOVi), builds controls with [Video Depth Anything](https://huggingface.co/depth-anything/Video-Depth-Anything-Small) on CPU and scores all 1,215 frames. Mean scene SSIM was **0.920935** and PSNR was **24.71210 dB**.

```bash
python3 -m evaluation.movi_longvie2.evaluate_ascend910b
```
