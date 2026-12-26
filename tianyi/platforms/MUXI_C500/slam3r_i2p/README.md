# SLAM3R Image-to-Points on MetaX C500

SLAM3R Image-to-Points predicts a point map and confidence map for each of two RGB frames in the first camera's coordinates. C500 uses the same FP32 checkpoint, 224-pixel preprocessing and first-frame reference as A100. [Model weights](https://huggingface.co/siyan824/slam3r_i2p/tree/cc168f3855052a207a579cc6f421b110cd75db7e) · [Author source](https://github.com/PKU-VCL-3DV/SLAM3R/tree/f531d841ab743217a4464344119a350eb0556d17)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads the checkpoint from Hugging Face.

Example inputs · [kitchen-00.jpg](../../../models/slam3r_i2p/kitchen-00.jpg) · [kitchen-08.jpg](../../../models/slam3r_i2p/kitchen-08.jpg)

```sh
bash tianyi/platforms/MUXI_C500/slam3r_i2p/run.sh \
  --first /workspace/tianyi/models/slam3r_i2p/kitchen-00.jpg \
  --second /workspace/tianyi/models/slam3r_i2p/kitchen-08.jpg \
  --output /outputs/points.npz
```

## Evaluation

```sh
python3 evaluation/seven_scenes_points/evaluate_MUXIC500.py --model slam3r_i2p
```

The evaluator downloads Chess sequence 03 from Microsoft 7-Scenes and runs frames 0 and 10 together. The mean scale-aligned Chamfer distance was **0.385069 m** on C500 and **0.384912 m** on A100. [Evaluation](../../../../evaluation/seven_scenes_points)
