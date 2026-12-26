# VGGT-1B on MetaX C500

VGGT estimates camera parameters from ordered RGB views. Both platforms load the same FP32 checkpoint and use BF16 autocast for the model forward pass. The output contains world-to-camera extrinsics and camera intrinsics for each view. [Hugging Face checkpoint](https://huggingface.co/facebook/VGGT-1B/tree/860abec7937da0a4c03c41d3c269c366e82abdf9)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)

Example inputs · [kitchen-00.jpg](../../../models/vggt_1b/kitchen-00.jpg) · [kitchen-08.jpg](../../../models/vggt_1b/kitchen-08.jpg)

```sh
bash tianyi/platforms/MUXI_C500/vggt_1b/run.sh \
  --images /workspace/tianyi/models/vggt_1b/kitchen-00.jpg \
           /workspace/tianyi/models/vggt_1b/kitchen-08.jpg \
  --output /outputs/cameras.npz
```

The CO3D evaluation uses eight views for each of 50 scenes, scoring all 28 view pairs per scene. Mean relative pose AUC@30° was 0.972238 on both platforms. [Dataset and scoring](../../../../evaluation/co3d_pose/README.md)

```sh
python3 -m evaluation.co3d_pose.evaluate_MUXIC500 --model vggt_1b
```
