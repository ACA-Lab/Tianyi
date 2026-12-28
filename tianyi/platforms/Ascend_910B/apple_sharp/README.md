# Apple SHARP on Ascend 910B

Predict a scene of 3D Gaussians from one image. The runner downloads the [SHARP checkpoint](https://huggingface.co/apple/Sharp).

```bash
bash tianyi/platforms/Ascend_910B/apple_sharp/run.sh --image /workspace/tianyi/models/apple_sharp/castle.jpg --output /outputs/scene.ply
```

Evaluate both directions of the eight [ETH3D relief pairs](../../../../evaluation/eth3d_sharp/). The runner fetches [images and camera poses](https://huggingface.co/datasets/Uniiii/eth3d_v2), renders on CPU and scores full-resolution views on the NPU. Results go to `outputs/eth3d_sharp/metrics.json`.

```bash
bash tianyi/platforms/Ascend_910B/apple_sharp/run.sh --evaluate
```
