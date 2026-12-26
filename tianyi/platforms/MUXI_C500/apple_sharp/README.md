# Apple SHARP on MetaX C500

Apple SHARP predicts a 3D Gaussian scene from a single image and saves it as a PLY. C500 uses the same public checkpoint and FP32 predictor as A100. The evaluation uses GSplat 1.5.3 compiled with the MetaX CUDA bridge for calibrated novel-view rendering. [Model weights](https://huggingface.co/apple/Sharp/tree/50753d96c1f7ad0bae4184ddfb6aa98bca975f29) · [Author source and licenses](https://github.com/apple/ml-sharp/tree/aed6527499ef91cba3b54c18d49a870f25947190)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads the checkpoint from Hugging Face.

Example input · [castle.jpg](../../../models/apple_sharp/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/apple_sharp/run.sh \
  --image /workspace/tianyi/models/apple_sharp/castle.jpg --output /outputs/scene.ply
```

## Evaluation

```sh
python3 evaluation/eth3d_sharp/evaluate_MUXIC500.py --model apple_sharp
```

The evaluator downloads the ETH3D relief images and camera calibration. It renders both directions of eight pairs at 6212 × 4141 and averages DISTS and LPIPS across pairs. The archived DISTS was **0.198655** on C500 and **0.198152** on A100. [Evaluation](../../../../evaluation/eth3d_sharp)
